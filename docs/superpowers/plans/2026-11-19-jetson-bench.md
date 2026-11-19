# Benchmark do modelo de olhos na Jetson — Plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Um script independente que roda o `eye_state.onnx` nos recortes de `training/data/live` e imprime acurácia, latência e backend, no Mac e na Jetson Nano.

**Architecture:** Um único arquivo `scripts/bench_jetson.py`, que não importa nada de `src/`. Funções puras (carregar amostras, classificar, medir latência, resumir) mais um `main()` com argparse. Os testes rodam no Mac com o pytest do projeto.

**Tech Stack:** Python compatível com 3.6, numpy, opencv (`cv2`), onnxruntime (`onnxruntime-gpu` na Jetson).

**Spec:** `docs/superpowers/specs/2026-11-19-jetson-bench-design.md`

## Global Constraints

- O script precisa rodar em **Python 3.6**: sem `from __future__ import annotations`, sem `dataclasses`, sem `:=`, sem genéricos `list[str]`/`dict[...]` nas anotações (use `typing.List` ou omita), sem `pathlib.Path.is_relative_to`/`str.removeprefix`. f-strings são permitidas.
- Imports permitidos: só a stdlib, `numpy`, `cv2` e `onnxruntime`. Nada de `src/` nem `config`.
- Modelo: entrada `"input"` (N,1,64,64) float32 em [0,1], saída `"logit"` (N,1); `p_closed = sigmoid(logit)`; fechado se `p_closed > 0.5`.
- Pré-processamento idêntico a `training/eyestate/datasets.py:load_gray`: `cv2.imread(GRAYSCALE)` → `cv2.resize((64,64), INTER_AREA)` → `/255.0` float32.
- Rótulos: `open` = 0, `closed` = 1, a partir de `<data>/{open,closed}/*.png` (ordenados).
- Referência no Mac: acurácia 92,2% em 1.312 recortes.

## Review Focus

1. `--data` sem as pastas `open/`/`closed/`, ou vazias → mensagem clara e saída com código ≠ 0, não divisão por zero.
2. `--model` inexistente → mensagem clara com o caminho, não stack trace do onnxruntime.
3. CUDA indisponível (Mac, ou wheel sem GPU) → cai para CPU e a saída diz qual backend rodou de fato (`session.get_providers()[0]`).
4. PNG ilegível → erro com o caminho do arquivo.
5. Sintaxe além do 3.6 escapando → verificada com `vermin` na Task 2.

---

### Task 1: Funções do benchmark

**Files:**
- Create: `scripts/bench_jetson.py`
- Test: `tests/test_bench_jetson.py`

**Interfaces:**
- Produces (em `scripts/bench_jetson.py`):
  - `load_samples(data_dir: str) -> Tuple[np.ndarray, np.ndarray]`: retorna `(x, y)`, com `x` (N,1,64,64) float32 e `y` (N,) int. Levanta `SystemExit` com mensagem se não houver nenhum PNG; levanta `FileNotFoundError(path)` se um PNG não abrir.
  - `make_session(model_path: str, force_cpu: bool = False) -> ort.InferenceSession`: usa `["CUDAExecutionProvider", "CPUExecutionProvider"]` se CUDA estiver em `ort.get_available_providers()` e `force_cpu` for falso; caso contrário, só CPU. Levanta `SystemExit` se o arquivo não existir.
  - `predict(session, x: np.ndarray, batch: int = 256) -> np.ndarray`: p_closed (N,).
  - `accuracy(p: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> float`
  - `measure_latency(session, x: np.ndarray, batch: int = 2, warmup: int = 20, runs: int = 500) -> Dict[str, float]`: chaves `mean_ms`, `p95_ms`, `per_s` (lotes por segundo = 1000/mean_ms). Usa `time.perf_counter`. O lote de 2 corresponde a um quadro (dois olhos).

- [ ] **Step 1: Escrever os testes que falham**

Em `tests/test_bench_jetson.py`, importe `from scripts import bench_jetson as b` (o pytest já usa `pythonpath = ["."]`). Use `tmp_path` e PNGs sintéticos gravados com `cv2.imwrite`.

```python
def test_load_samples_labels_and_shape(tmp_path):
    # 2 PNGs 80x80 em open/, 1 em closed/
    x, y = b.load_samples(str(tmp_path))
    assert x.shape == (3, 1, 64, 64) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert y.tolist() == [0, 0, 1]

def test_load_samples_empty_dir_exits(tmp_path):
    with pytest.raises(SystemExit):
        b.load_samples(str(tmp_path))

def test_make_session_missing_model_exits(tmp_path):
    with pytest.raises(SystemExit):
        b.make_session(str(tmp_path / "nope.onnx"))

def test_accuracy_threshold():
    assert b.accuracy(np.array([0.9, 0.1, 0.6, 0.4]), np.array([1, 0, 0, 0])) == 0.75

# Os testes abaixo usam model/eye_state.onnx; pytest.skip se o arquivo não existir.
def test_predict_matches_classifier(tmp_path):
    # p de b.predict == src.eye_state.classifier.EyeStateClassifier.predict nos mesmos x[:,0]
    # (np.allclose, atol=1e-5); prova que o pré-processamento/sigmoid batem com o app
def test_measure_latency_keys():
    s = b.make_session("model/eye_state.onnx", force_cpu=True)
    r = b.measure_latency(s, np.zeros((4, 1, 64, 64), np.float32), warmup=2, runs=10)
    assert set(r) == {"mean_ms", "p95_ms", "per_s"} and r["mean_ms"] > 0 and r["p95_ms"] >= r["mean_ms"] * 0.5
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `uv run pytest tests/test_bench_jetson.py -v`
Expected: FAIL (`ModuleNotFoundError`/`ImportError` de `scripts.bench_jetson`)

- [ ] **Step 3: Implementar as cinco funções em `scripts/bench_jetson.py`**

Seguindo as Global Constraints (sintaxe do 3.6, `typing` para anotações). O `measure_latency` monta os lotes ciclando sobre `x` (`x[i % N]` …), para não medir sempre a mesma imagem.

- [ ] **Step 4: Rodar e ver passar**

Run: `uv run pytest tests/test_bench_jetson.py -v`
Expected: PASS (todos)

- [ ] **Step 5: Commit**

```bash
git add scripts/bench_jetson.py tests/test_bench_jetson.py
git commit -m "feat: funções do benchmark do modelo de olhos para a Jetson"
```

### Task 2: CLI, verificação do 3.6 e instruções da Jetson

**Files:**
- Modify: `scripts/bench_jetson.py` (adicionar `main()`)
- Modify: `tests/test_bench_jetson.py`
- Modify: `README.md` (nova seção "Benchmark na Jetson Nano")

**Interfaces:**
- Consumes: as funções da Task 1.
- Produces: `main(argv: Optional[List[str]] = None) -> Dict[str, object]`, com argumentos `--model` (padrão `model/eye_state.onnx`), `--data` (padrão `training/data/live`), `--cpu`, `--runs` (padrão 500). Imprime e retorna `{"backend", "n", "accuracy", "mean_ms", "p95_ms", "per_s"}`.

- [ ] **Step 1: Escrever o teste que falha**

```python
def test_main_prints_report(tmp_path, capsys):
    # pula se model/eye_state.onnx não existir; monta open/ e closed/ sintéticos
    r = b.main(["--data", str(tmp_path), "--cpu", "--runs", "10"])
    assert r["backend"] == "CPUExecutionProvider" and r["n"] == 3
    out = capsys.readouterr().out
    for word in ("Backend", "Acurácia", "Latência", "quadros/s"):
        assert word in out
```

- [ ] **Step 2: Rodar e ver falhar**

Run: `uv run pytest tests/test_bench_jetson.py::test_main_prints_report -v`
Expected: FAIL (`AttributeError: ... has no attribute 'main'`)

- [ ] **Step 3: Implementar `main` e o `if __name__ == "__main__": main()`**

Saída de texto simples, por exemplo:

```
Backend:   CUDAExecutionProvider
Recortes:  1312
Acurácia:  92.2%
Latência:  1.84 ms/quadro (p95 2.10 ms) → 543 quadros/s   [lote de 2 olhos]
```

- [ ] **Step 4: Rodar todos os testes**

Run: `uv run pytest -v`
Expected: PASS (o suite inteiro do edge)

- [ ] **Step 5: Verificar a compatibilidade com o 3.6**

Run: `uvx vermin --no-tips --violations -t=3.6- scripts/bench_jetson.py`
Expected: nenhuma violação (código de saída 0). Se o vermin acusar algo, corrija e rode de novo.

- [ ] **Step 6: Rodar de verdade no Mac**

Run: `uv run python scripts/bench_jetson.py --cpu`
Expected: `Recortes: 1312` e `Acurácia: 92.2%` (± 0,1). Anote a latência do Mac no README.

- [ ] **Step 7: Seção no README**

Com: os números do Mac (Step 6); o passo a passo na Jetson (JetPack 4.6.x; `sudo apt install python3-pip python3-opencv python3-numpy`; instalar a wheel `onnxruntime-gpu` para Python 3.6/JetPack 4.6 da Jetson Zoo; copiar `scripts/bench_jetson.py`, `model/eye_state.onnx` e `training/data/live/` com `scp`, preservando a estrutura; rodar `python3 bench_jetson.py --model eye_state.onnx --data live`); e uma linha "Jetson Nano: _a preencher_" para o resultado.

- [ ] **Step 8: Commit**

```bash
git add scripts/bench_jetson.py tests/test_bench_jetson.py README.md
git commit -m "feat: CLI do benchmark e instruções para rodar na Jetson Nano"
```
