import pytest

from helio_jetson.vitals import parse_tegrastats

NANO_LINE = ("RAM 1534/3964MB (lfb 412x4MB) SWAP 0/1982MB (cached 0MB) CPU [12%@1479,8%@1479,15%@1479,6%@1479] "
             "EMC_FREQ 3%@1600 GR3D_FREQ 38%@921 APE 25 PLL@33.5C CPU@36C PMIC@50C GPU@34.5C AO@41.5C "
             "thermal@35.25C POM_5V_IN 2730/2650 POM_5V_GPU 120/110 POM_5V_CPU 640/600")


def test_parse_tegrastats_nano_line():
    v = parse_tegrastats(NANO_LINE)
    assert v["ram_used_mb"] == 1534 and v["ram_total_mb"] == 3964
    assert v["cpu_pct"] == pytest.approx((12 + 8 + 15 + 6) / 4.0)
    assert v["gpu_pct"] == 38
    assert v["temp_c"] == pytest.approx(41.5)
    assert v["power_mw"] == 2730


def test_parse_tegrastats_with_offline_cores():
    v = parse_tegrastats("RAM 100/3964MB CPU [10%@1479,off,off,20%@1479] GR3D_FREQ 0%@76 CPU@30C")
    assert v["cpu_pct"] == 15
    assert v["power_mw"] is None
    assert v["temp_c"] == 30


def test_parse_tegrastats_line_from_helio_jetson_5w():
    # real line from helio-jetson (eMMC module, 5W): no POM_* power rails, two cores off
    line = ("RAM 1409/3964MB (lfb 456x4MB) SWAP 0/1982MB (cached 0MB) CPU [2%@102,2%@102,off,off] EMC_FREQ 0% "
            "GR3D_FREQ 0% PLL@35C CPU@36.5C PMIC@50C GPU@37C AO@46.5C thermal@36.75C")
    v = parse_tegrastats(line)
    assert v["ram_used_mb"] == 1409 and v["cpu_pct"] == 2 and v["gpu_pct"] == 0
    assert v["temp_c"] == pytest.approx(46.5)
    assert v["power_mw"] is None


def test_parse_tegrastats_garbage_returns_none():
    assert parse_tegrastats("hello") is None
