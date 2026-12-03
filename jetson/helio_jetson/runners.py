"""Backends de inferência com a mesma interface:

    runner.input_name -> str
    runner.run({input_name: array}) -> {output_name: array}
    runner.name -> texto mostrado na página

OrtRunner: ONNX Runtime na CPU (Mac: testes e execução local).
TrtRunner: TensorRT na GPU (Jetson).
"""


class OrtRunner(object):
    name = "ONNX Runtime (CPU)"

    def __init__(self, onnx_path):
        import onnxruntime as ort  # só existe no Mac

        self._session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self._session.get_inputs()[0].name
        self._outputs = [o.name for o in self._session.get_outputs()]

    def run(self, feed):
        values = self._session.run(self._outputs, feed)
        return dict(zip(self._outputs, values))


class _Cuda(object):
    """O mínimo do libcudart via ctypes (a Jetson não tem pycuda)."""
    H2D, D2H = 1, 2

    def __init__(self):
        import ctypes

        self.ct = ctypes
        lib = None
        for name in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("libcudart.so nao encontrado")
        self.lib = lib

    def _check(self, err, what):
        if err != 0:
            raise RuntimeError("CUDA %s falhou (erro %d)" % (what, err))

    def malloc(self, nbytes):
        ptr = self.ct.c_void_p()
        self._check(self.lib.cudaMalloc(self.ct.byref(ptr), self.ct.c_size_t(nbytes)), "cudaMalloc")
        return ptr.value

    def to_device(self, dev, arr):
        self._check(self.lib.cudaMemcpy(self.ct.c_void_p(dev), self.ct.c_void_p(arr.ctypes.data),
                                        self.ct.c_size_t(arr.nbytes), self.H2D), "cudaMemcpy H2D")

    def to_host(self, arr, dev):
        self._check(self.lib.cudaMemcpy(self.ct.c_void_p(arr.ctypes.data), self.ct.c_void_p(dev),
                                        self.ct.c_size_t(arr.nbytes), self.D2H), "cudaMemcpy D2H")


class TrtRunner(object):
    """Engine TensorRT 8.2 (.engine gerado pelo trtexec). Entrada com lote dinâmico usa o perfil 0;
    os buffers da GPU são alocados uma vez, no tamanho máximo do perfil."""
    name = "TensorRT FP16 (GPU)"

    def __init__(self, engine_path):
        import numpy as np
        import tensorrt as trt

        self.np = np
        self.cuda = _Cuda()
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("nao consegui carregar %s" % engine_path)
        self.context = self.engine.create_execution_context()
        self._io = []  # (index, name, is_input, dtype, dynamic)
        self.input_name = None
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            is_input = self.engine.binding_is_input(i)
            dtype = np.dtype(trt.nptype(self.engine.get_binding_dtype(i)))
            dynamic = -1 in tuple(self.engine.get_binding_shape(i))
            if is_input:
                if self.input_name is None:
                    self.input_name = name
                if dynamic:  # fixa a maior forma do perfil para dimensionar os buffers
                    self.context.set_binding_shape(i, tuple(self.engine.get_profile_shape(0, i)[2]))
            self._io.append((i, name, is_input, dtype, dynamic))
        self.bindings = []
        for i, name, is_input, dtype, dynamic in self._io:
            shape = tuple(self.context.get_binding_shape(i))
            self.bindings.append(self.cuda.malloc(int(np.prod(shape)) * dtype.itemsize))

    def run(self, feed):
        np = self.np
        for i, name, is_input, dtype, dynamic in self._io:
            if is_input:
                x = np.ascontiguousarray(feed[name], dtype=dtype)
                if dynamic:
                    self.context.set_binding_shape(i, x.shape)
                self.cuda.to_device(self.bindings[i], x)
        if not self.context.execute_v2(self.bindings):
            raise RuntimeError("execute_v2 falhou")
        out = {}
        for i, name, is_input, dtype, dynamic in self._io:
            if not is_input:
                arr = np.empty(tuple(self.context.get_binding_shape(i)), dtype=dtype)
                self.cuda.to_host(arr, self.bindings[i])
                out[name] = arr
        return out
