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

#include <NvInferRuntime.h>
#include <dlfcn.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <set>
#include <string>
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
