using VlasovDG
using KernelAbstractions
using CUDA

println("KernelAbstractions loaded: ", pkgversion(KernelAbstractions))
println("CUDA loaded: ", pkgversion(CUDA))
println("CUDA.functional = ", CUDA.functional())
println("extension = ", Base.get_extension(VlasovDG, :VlasovDGCUDAExt))
if CUDA.functional()
    println("device = ", CUDA.name(CUDA.device()))
end
