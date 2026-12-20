module LingXiaoBoltzFastInterpolationsExt

using FastInterpolations: cubic_interp, linear_interp, pchip_interp
using LingXiaoBoltz.ExtensionHooks: ExtensionHooks

ExtensionHooks._fi_pchip_interp(x, y) = pchip_interp(x, y)
ExtensionHooks._fi_linear_interp(x, y) = linear_interp(x, y)
ExtensionHooks._fi_cubic_interp(x, y) = cubic_interp(x, y)

end # module LingXiaoBoltzFastInterpolationsExt
