#include <encoders/registry.hpp>

// The encoder under development (always built) and the reference libraries. Each reference adapter lives in
// bench/encoders/<name>.cpp, is compiled only when its SLOP_WITH_<NAME> option is on (see bench/cmake/references/<name>.cmake),
// and exposes a factory declared here.
namespace slopbench { auto make_slop_encoder() -> std::unique_ptr<Encoder>; }
#if defined(SLOP_WITH_ETCPAK)
namespace slopbench { auto make_etcpak_encoder() -> std::unique_ptr<Encoder>; }
#endif
#if defined(SLOP_WITH_ISPC_TC)
namespace slopbench { auto make_ispc_tc_encoder() -> std::unique_ptr<Encoder>; }
#endif
#if defined(SLOP_WITH_RGBCX)
namespace slopbench { auto make_rgbcx_encoder() -> std::unique_ptr<Encoder>; }
#endif
#if defined(SLOP_WITH_ZAP)
namespace slopbench { auto make_zap_encoder() -> std::unique_ptr<Encoder>; }
#endif
#if defined(SLOP_WITH_BASISU_BC7F)
namespace slopbench { auto make_basisu_bc7f_encoder() -> std::unique_ptr<Encoder>; }
#endif
#if defined(SLOP_WITH_BC7E)
namespace slopbench { auto make_bc7e_encoder() -> std::unique_ptr<Encoder>; }
#endif

namespace slopbench {
    namespace {
        auto create_all() -> std::vector<std::unique_ptr<Encoder>> {
            std::vector<std::unique_ptr<Encoder>> list;
            list.push_back(make_slop_encoder());
#if defined(SLOP_WITH_ETCPAK)
            list.push_back(make_etcpak_encoder());
#endif
#if defined(SLOP_WITH_ISPC_TC)
            list.push_back(make_ispc_tc_encoder());
#endif
#if defined(SLOP_WITH_RGBCX)
            list.push_back(make_rgbcx_encoder());
#endif
#if defined(SLOP_WITH_ZAP)
            list.push_back(make_zap_encoder());
#endif
#if defined(SLOP_WITH_BASISU_BC7F)
            list.push_back(make_basisu_bc7f_encoder());
#endif
#if defined(SLOP_WITH_BC7E)
            list.push_back(make_bc7e_encoder());
#endif
            return list;
        }

        struct Registry {
            std::vector<std::unique_ptr<Encoder>> owned = create_all();
            std::vector<Encoder*> view;

            Registry() {
                for(const auto& encoder : owned) { view.push_back(encoder.get()); }
            }
        };

        auto registry() -> Registry& {
            static Registry instance;
            return instance;
        }
    }

    auto all_encoders() -> std::span<Encoder* const> { return registry().view; }

    auto find_encoder(std::string_view name) -> Encoder* {
        for(Encoder* encoder : all_encoders()) {
            if(encoder->name() == name) { return encoder; }
        }
        return nullptr;
    }
}
