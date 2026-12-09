// Copyright 2026 TIER IV, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Loads the built plugin libraries the way consumers do (dlopen) and checks which plugins
// each one provides: the sets must match the documented split and be disjoint.

#include "cuda_gtest_utils.hpp"

#include <NvInfer.h>
#include <NvInferRuntime.h>
#include <dlfcn.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace
{

using GetCreatorsFn = nvinfer1::IPluginCreatorInterface * const * (*)(std::int32_t &);

// The plugin libraries are never dlclose()d: their creators self-register with the global
// TensorRT registry at load time and must outlive the process.
std::set<std::string> plugin_names_of(const char * library_path)
{
  void * handle = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    ADD_FAILURE() << "dlopen(" << library_path << "): " << dlerror();
    return {};
  }
  EXPECT_NE(dlsym(handle, "setLoggerFinder"), nullptr) << dlerror();
  auto get_creators = reinterpret_cast<GetCreatorsFn>(dlsym(handle, "getCreators"));
  if (get_creators == nullptr) {
    ADD_FAILURE() << "dlsym(getCreators): " << dlerror();
    return {};
  }

  std::int32_t num_creators = 0;
  nvinfer1::IPluginCreatorInterface * const * creators = get_creators(num_creators);
  EXPECT_GT(num_creators, 0);

  std::set<std::string> names;
  for (std::int32_t i = 0; i < num_creators; ++i) {
    const nvinfer1::InterfaceInfo info = creators[i]->getInterfaceInfo();
    EXPECT_STREQ(info.kind, "PLUGIN CREATOR_V3ONE");
    auto * creator = static_cast<nvinfer1::IPluginCreatorV3One *>(creators[i]);
    EXPECT_STREQ(creator->getPluginNamespace(), "");
    EXPECT_TRUE(names.insert(creator->getPluginName()).second)
      << "duplicate plugin name " << creator->getPluginName();
  }
  return names;
}

const std::set<std::string> kCORE_PLUGINS{
  "Argsort",
  "QuickCumsumCuda",
  "SegmentCSR",
  "CustomUnique",
  "RotatePlugin",
  "SelectAndPadPlugin",
  "SparseDeformableAggregation",
  "MultiScaleDeformableAttentionPlugin"};

const std::set<std::string> kSPCONV_PLUGINS{
  "GetIndicePairs", "GetIndicePairsImplicitGemm", "ImplicitGemm", "IndiceConv"};

class SilentLogger : public nvinfer1::ILogger
{
public:
  void log([[maybe_unused]] Severity severity, [[maybe_unused]] const char * msg) noexcept override
  {
  }
};

// The creator of a plugin of the core library. A TensorRT runtime is created first, so that the
// plugin can report rejected parameters through the global TensorRT logger.
nvinfer1::IPluginCreatorV3One * core_creator(const std::string & plugin_name)
{
  static SilentLogger logger;
  static std::unique_ptr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(logger)};
  void * handle = dlopen(CORE_PLUGIN_LIBRARY, RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    ADD_FAILURE() << "dlopen(" << CORE_PLUGIN_LIBRARY << "): " << dlerror();
    return nullptr;
  }
  std::int32_t num_creators = 0;
  auto * const * creators =
    reinterpret_cast<GetCreatorsFn>(dlsym(handle, "getCreators"))(num_creators);
  for (std::int32_t i = 0; i < num_creators; ++i) {
    auto * creator = static_cast<nvinfer1::IPluginCreatorV3One *>(creators[i]);
    if (plugin_name == creator->getPluginName()) {
      return creator;
    }
  }
  ADD_FAILURE() << "no creator for " << plugin_name;
  return nullptr;
}

struct SparseDeformableAggregationFields
{
  std::vector<std::int32_t> grid_dims{16, 16, 4, 8, 8, 2};
  std::vector<float> voxel_sizes{0.4F, 0.8F};
  std::vector<float> grid_origin{-3.2F, -3.2F, -1.0F};
  std::vector<float> min_occupancy{0.05F};

  std::unique_ptr<nvinfer1::IPluginV3> create(nvinfer1::IPluginCreatorV3One & creator) const
  {
    const std::vector<nvinfer1::PluginField> fields{
      {"grid_dims", grid_dims.data(), nvinfer1::PluginFieldType::kINT32,
       static_cast<std::int32_t>(grid_dims.size())},
      {"voxel_sizes", voxel_sizes.data(), nvinfer1::PluginFieldType::kFLOAT32,
       static_cast<std::int32_t>(voxel_sizes.size())},
      {"grid_origin", grid_origin.data(), nvinfer1::PluginFieldType::kFLOAT32,
       static_cast<std::int32_t>(grid_origin.size())},
      {"min_occupancy", min_occupancy.data(), nvinfer1::PluginFieldType::kFLOAT32,
       static_cast<std::int32_t>(min_occupancy.size())}};
    const nvinfer1::PluginFieldCollection collection{
      static_cast<std::int32_t>(fields.size()), fields.data()};
    return std::unique_ptr<nvinfer1::IPluginV3>(
      creator.createPlugin("aggregation", &collection, nvinfer1::TensorRTPhase::kBUILD));
  }
};

nvinfer1::DynamicPluginTensorDesc tensor_desc(
  std::initializer_list<std::int64_t> dims, const nvinfer1::DataType type)
{
  nvinfer1::DynamicPluginTensorDesc desc{};
  desc.desc.dims.nbDims = static_cast<std::int32_t>(dims.size());
  std::copy(dims.begin(), dims.end(), desc.desc.dims.d);
  desc.desc.type = type;
  desc.desc.format = nvinfer1::TensorFormat::kLINEAR;
  return desc;
}

// Configures a plugin of the default fields (2 levels) with batch B and P key points per anchor
std::int32_t configure_aggregation(
  nvinfer1::IPluginV3OneBuild & build, const std::int64_t batch, const std::int64_t num_points)
{
  constexpr std::int64_t num_anchors = 900;
  constexpr std::int64_t num_groups = 8;
  constexpr std::int64_t num_channels = 256;
  const auto float_type = nvinfer1::DataType::kFLOAT;
  const std::vector<nvinfer1::DynamicPluginTensorDesc> inputs{
    tensor_desc({batch, num_anchors, num_points, 3}, float_type),
    tensor_desc({batch, num_anchors, 2 * num_points, num_groups}, float_type),
    tensor_desc({101, num_channels}, float_type),
    tensor_desc({51, num_channels}, float_type),
    tensor_desc({4, 16, 16}, nvinfer1::DataType::kINT32),
    tensor_desc({2, 8, 8}, nvinfer1::DataType::kINT32)};
  const auto output = tensor_desc({batch, num_anchors, num_channels}, float_type);
  return build.configurePlugin(inputs.data(), static_cast<std::int32_t>(inputs.size()), &output, 1);
}

// Adds the plugin to a TensorRT network with the first num_inputs of its 6 inputs (B = 1, P = 13),
// which makes TensorRT call getOutputShapes. Returns the output dims, nbDims -1 if the layer
// failed.
nvinfer1::Dims network_output_dims(nvinfer1::IPluginV3 & plugin, const std::int32_t num_inputs)
{
  static SilentLogger logger;
  const std::unique_ptr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
  const std::unique_ptr<nvinfer1::INetworkDefinition> network{builder->createNetworkV2(0)};
  const std::vector<std::pair<nvinfer1::Dims, nvinfer1::DataType>> shapes{
    {nvinfer1::Dims4{1, 900, 13, 3}, nvinfer1::DataType::kFLOAT},
    {nvinfer1::Dims4{1, 900, 26, 8}, nvinfer1::DataType::kFLOAT},
    {nvinfer1::Dims2{101, 256}, nvinfer1::DataType::kFLOAT},
    {nvinfer1::Dims2{51, 256}, nvinfer1::DataType::kFLOAT},
    {nvinfer1::Dims3{4, 16, 16}, nvinfer1::DataType::kINT32},
    {nvinfer1::Dims3{2, 8, 8}, nvinfer1::DataType::kINT32}};
  std::vector<nvinfer1::ITensor *> inputs;
  for (std::int32_t i = 0; i < num_inputs; ++i) {
    const std::string name = "input_" + std::to_string(i);
    inputs.push_back(network->addInput(name.c_str(), shapes[i].second, shapes[i].first));
  }
  auto * layer = network->addPluginV3(inputs.data(), num_inputs, nullptr, 0, plugin);
  if (layer == nullptr) {
    nvinfer1::Dims failed{};
    failed.nbDims = -1;
    return failed;
  }
  return layer->getOutput(0)->getDimensions();
}

}  // namespace

TEST(PluginLibrariesTest, CoreLibraryProvidesTheCudaOnlyPlugins)
{
  EXPECT_EQ(plugin_names_of(CORE_PLUGIN_LIBRARY), kCORE_PLUGINS);
}

TEST(PluginLibrariesTest, SparseDeformableAggregationRejectsInvalidParameters)
{
  auto * creator = core_creator("SparseDeformableAggregation");
  ASSERT_NE(creator, nullptr);

  EXPECT_NE(SparseDeformableAggregationFields{}.create(*creator), nullptr);
  EXPECT_EQ(
    creator->createPlugin("aggregation", nullptr, nvinfer1::TensorRTPhase::kBUILD), nullptr);

  std::vector<SparseDeformableAggregationFields> invalid(9);
  invalid[0].voxel_sizes = {};
  invalid[1].voxel_sizes = {0.1F, 0.2F, 0.4F, 0.8F, 1.6F};
  invalid[1].grid_dims.resize(15, 4);
  invalid[2].grid_dims = {16, 16, 4};
  invalid[3].grid_origin = {0.0F, 0.0F};
  invalid[4].min_occupancy = {};
  invalid[5].min_occupancy = {0.0F};
  invalid[6].min_occupancy = {0.05F, 0.05F};
  invalid[7].voxel_sizes = {0.4F, 0.0F};
  invalid[8].grid_dims = {16, 16, 4, 8, 0, 2};
  for (std::size_t index = 0; index < invalid.size(); ++index) {
    EXPECT_EQ(invalid[index].create(*creator), nullptr) << "invalid fields " << index;
  }
}

TEST(PluginLibrariesTest, SparseDeformableAggregationRejectsInvalidShapes)
{
  SKIP_TEST_IF_CUDA_UNAVAILABLE();

  auto * creator = core_creator("SparseDeformableAggregation");
  ASSERT_NE(creator, nullptr);
  const auto plugin = SparseDeformableAggregationFields{}.create(*creator);
  ASSERT_NE(plugin, nullptr);
  auto * build = static_cast<nvinfer1::IPluginV3OneBuild *>(
    plugin->getCapabilityInterface(nvinfer1::PluginCapabilityType::kBUILD));
  ASSERT_NE(build, nullptr);

  EXPECT_EQ(configure_aggregation(*build, 1, 13), 0);
  // A batch that is not known yet at build time passes
  EXPECT_EQ(configure_aggregation(*build, -1, 13), 0);
  EXPECT_NE(configure_aggregation(*build, 2, 13), 0);
  // 2 * 400 samples need 76800 bytes of shared memory per block
  EXPECT_NE(configure_aggregation(*build, 1, 400), 0);
}

// A wrong input count fails the layer instead of aborting the process in getOutputShapes
TEST(PluginLibrariesTest, SparseDeformableAggregationOutputShapes)
{
  SKIP_TEST_IF_CUDA_UNAVAILABLE();

  auto * creator = core_creator("SparseDeformableAggregation");
  ASSERT_NE(creator, nullptr);
  const auto plugin = SparseDeformableAggregationFields{}.create(*creator);
  ASSERT_NE(plugin, nullptr);

  const nvinfer1::Dims output = network_output_dims(*plugin, 6);
  ASSERT_EQ(output.nbDims, 3);
  EXPECT_EQ(output.d[0], 1);
  EXPECT_EQ(output.d[1], 900);
  EXPECT_EQ(output.d[2], 256);
  EXPECT_LT(network_output_dims(*plugin, 5).nbDims, 1);
}

#ifdef SPCONV_PLUGIN_LIBRARY
TEST(PluginLibrariesTest, SpconvLibraryProvidesTheSparseConvolutionPlugins)
{
  EXPECT_EQ(plugin_names_of(SPCONV_PLUGIN_LIBRARY), kSPCONV_PLUGINS);
}

TEST(PluginLibrariesTest, LibrariesProvideDisjointPluginSets)
{
  const std::set<std::string> core = plugin_names_of(CORE_PLUGIN_LIBRARY);
  const std::set<std::string> spconv = plugin_names_of(SPCONV_PLUGIN_LIBRARY);
  std::set<std::string> both;
  std::set_intersection(
    core.begin(), core.end(), spconv.begin(), spconv.end(), std::inserter(both, both.begin()));
  EXPECT_TRUE(both.empty()) << "plugin provided by both libraries: " << *both.begin();
}
#endif
