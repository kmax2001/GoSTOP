from distutils.core import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
from setuptools import setup, find_packages
setup(
    name='BlinkTrack',
    version="0.1",
    ext_modules=[
        # CUDAExtension(name="ev_graph_cuda",
        #               sources=['src/graph/ev_graph.cu'])
    ],
    cmdclass={
        'build_ext': BuildExtension
    },
    packages = find_packages()
)
