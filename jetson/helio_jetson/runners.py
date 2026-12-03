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
