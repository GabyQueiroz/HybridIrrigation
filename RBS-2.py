"""
RBS-2: o RBS do artigo (regras de RBS-1.py, em rule_engine) acoplado ao AquaCrop-OSPy.

Dois modos:
  1) malha fechada (padrao): a cada dia as regras leem a umidade simulada que
     resultou das proprias decisoes anteriores (ideia da Secao IV-I);
  2) replay em malha aberta (--replay arq.csv): aplica laminas diarias ja decididas,
     como na avaliacao dos quatro ciclos (Secao III-G).

Uso:
    python RBS-2.py --clima dados_DV.xlsx --inicio 2017-05-01
    python RBS-2.py --clima dados_DV.xlsx --inicio 2026-03-01 --replay rbs_ciclo3.csv

Clima (.xlsx ou .csv): Date, MinTemp, MaxTemp, Precipitation, ReferenceET e,
opcionalmente, ForecastPrecipitation. Replay (.csv): Date, Depth.

Dependencias: pip install aquacrop==3.0.12 rule-engine pandas openpyxl
RBS-1.py deve estar na mesma pasta.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import warnings
from datetime import date, datetime, time, timedelta
from pathlib import Path

os.environ["DEVELOPMENT"] = "True"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import aquacrop.initialize.compute_variables as _cv
from aquacrop import (AquaCropModel, Crop, InitialWaterContent,
                      IrrigationManagement, Soil)

# O nome "RBS-1.py" tem hifen, por isso e carregado pelo caminho.
_spec = importlib.util.spec_from_file_location("rbs1", Path(__file__).with_name("RBS-1.py"))
rbs1 = importlib.util.module_from_spec(_spec)
sys.modules["rbs1"] = rbs1
_spec.loader.exec_module(rbs1)

# Compatibilidade com AquaCrop-OSPy 3.0.x (mesma correcao de RL-PPO.py): a cultura
# auxiliar de pousio nao pode ser 'custom' sem parametros.
_CropOriginal = _cv.Crop
_cv.Crop = lambda nome, plantio, colheita=None, **kw: _CropOriginal(
    "Maize" if nome == "custom" and not kw else nome, plantio, colheita, **kw)

DIAS_CICLO = 30


def criar_solo() -> Soil:
    """Solo de Dois Vizinhos (Tabela 10; Ksat em mm/dia)."""
    solo = Soil("custom", cn=46, rew=7)
    for wp, fc, sat, ksat in ((0.268, 0.434, 0.620, 47.2), (0.279, 0.439, 0.618, 14.3),
                              (0.301, 0.480, 0.618, 9.1), (0.293, 0.500, 0.611, 8.0)):
        solo.add_layer(thickness=0.1, thWP=wp, thFC=fc, thS=sat, Ksat=ksat, penetrability=100)
    return solo


def criar_cultura(inicio: date) -> Crop:
    """Alface: Tabela 10 e, no que ela omite, os valores do repositorio.

    Tres valores diferem do repositorio por causa das unidades do AquaCrop-OSPy:
      WP    1700 -> 17.0  (g/m2)
      HI0     85 -> 0.85  (fracao)
      YldWC   90 -> 5     (a versao 3.0.12 calcula fresco = seco / (YldWC/100), isto
                           e, usa a % de materia SECA; 95% de agua -> 5, a razao
                           fresco/seco = 20 da Tabela 16)
    """
    return Crop(
        "custom", planting_date=inicio.strftime("%m/%d"),
        # O AquaCrop-OSPy encerra na vespera de harvest_date; com inicio + 30 dias, os
        # 30 dias sao simulados (com inicio + 29, seriam 29).
        harvest_date=(inicio + timedelta(days=DIAS_CICLO)).strftime("%m/%d"),
        CropType=1, PlantMethod=0, CalendarType=1, SwitchGDD=0,
        EmergenceCD=8, MaxRootingCD=20, SenescenceCD=29, MaturityCD=30,
        HIstart=6, HIstartCD=15, FloweringCD=0, YldFormCD=7,
        Tbase=10.0, Tupp=30.0, Zmin=0.10, Zmax=0.30, fshape_r=15,
        SxTopQ=0.06, SxBotQ=0.012, CCx=0.85, CGC_CD=0.9, CDC_CD=0.08, Kcb=1.10,
        WP=17.0, WPy=100, fsink=1, HI0=0.85, YldWC=5,
        fshape_w1=2.5, fshape_w2=3.0, fshape_w3=3.0, fshape_w4=1.0,
        p_up1=0.40, p_up2=0.50, p_up3=0.85, p_up4=0.90,
        p_lo1=0.20, p_lo2=0.25, p_lo3=0.30, p_lo4=0.45,
        Tmin_up=8, Tmax_up=40, Aer=5, LagAer=3,
        PlantPop=160000, SeedSize=15, Determinant=1)


def ler_clima(caminho) -> pd.DataFrame:
    caminho = str(caminho)
    if caminho.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(caminho)
    else:
        df = pd.read_csv(caminho, sep=None, engine="python")
    df.columns = [str(c).strip() for c in df.columns]
    colunas = ["MinTemp", "MaxTemp", "Precipitation", "ReferenceET"]
    faltam = [c for c in colunas + ["Date"] if c not in df.columns]
    if faltam:
        raise SystemExit(f"{caminho}: faltam as colunas {faltam}")
    if "ForecastPrecipitation" in df.columns:
        colunas.append("ForecastPrecipitation")
    for c in colunas:
        if not pd.api.types.is_numeric_dtype(df[c]):    # virgula decimal
            df[c] = df[c].astype(str).str.strip().str.replace(",", ".").astype(float)
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    return df[colunas + ["Date"]].sort_values("Date").reset_index(drop=True)


def recortar_ciclo(clima: pd.DataFrame, inicio: date) -> tuple[pd.DataFrame, float]:
    """Os 30 dias do ciclo e a chuva da vespera (0 se nao houver registro)."""
    t0 = pd.Timestamp(inicio)
    ciclo = clima[(clima.Date >= t0) & (clima.Date < t0 + pd.Timedelta(days=DIAS_CICLO))]
    ciclo = ciclo.reset_index(drop=True)
    if len(ciclo) != DIAS_CICLO or ciclo.Date.duplicated().any():
        raise SystemExit(f"O clima precisa de {DIAS_CICLO} dias seguidos a partir de "
                         f"{inicio}; encontrados {ciclo.Date.nunique()}")
    if ciclo.isna().any().any():
        raise SystemExit("Ha valores vazios no clima do ciclo")
    vespera = clima.loc[clima.Date == t0 - pd.Timedelta(days=1), "Precipitation"]
    return ciclo, float(vespera.iloc[0]) if len(vespera) else 0.0


def umidade_zona_raiz(modelo, Z: float) -> float:
    """Sensor simulado: umidade volumetrica media (%) ate a profundidade Z."""
    dz = np.asarray(modelo._param_struct.Soil.Profile.dz, dtype=float)
    base = np.cumsum(dz)
    espessura = np.clip(Z - (base - dz), 0.0, dz)
    return float(np.sum(modelo._init_cond.th * espessura) / espessura.sum() * 100)


def simular(clima: pd.DataFrame, inicio: date, *, laminas=None, chuva_horaria=None,
            descontar_aplicado: bool = False):
    """Simula um ciclo. laminas=None usa as regras; uma lista de 30 valores faz replay.

    Retorna (tabela diaria, estatisticas finais, registros das decisoes).
    """
    ciclo, chuva_ontem = recortar_ciclo(clima, inicio)
    # O periodo precisa ir ate a data de colheita (dia 31), que nao e simulada; a linha
    # extra de clima e uma copia do ultimo dia e nao entra nos resultados.
    extra = ciclo.iloc[[-1]].copy()
    extra["Date"] += pd.Timedelta(days=1)
    tempo = pd.concat([ciclo, extra], ignore_index=True)[
        ["MinTemp", "MaxTemp", "Precipitation", "ReferenceET", "Date"]]
    modelo = AquaCropModel(
        inicio.strftime("%Y/%m/%d"),
        (inicio + timedelta(days=DIAS_CICLO)).strftime("%Y/%m/%d"),
        tempo, criar_solo(), criar_cultura(inicio),
        irrigation_management=IrrigationManagement(irrigation_method=5),
        initial_water_content=InitialWaterContent(       # 40% da TAW (Tabela 10)
            wc_type="Pct", method="Layer", depth_layer=[1, 2, 3, 4], value=[40] * 4))
    modelo._initialize()

    cfg = rbs1.ConfigUC("UC-SIM", inicio, descontar_aplicado=descontar_aplicado)
    linhas, registros = [], []
    for i, dia in ciclo.iterrows():
        d = dia.Date.date()
        est = rbs1.estagio_do_dia(cfg, d)
        theta = umidade_zona_raiz(modelo, est.Z)
        previsto = float(dia.get("ForecastPrecipitation", 0.0))
        aplicado = 0.0
        if laminas is not None:
            aplicado = float(laminas[i])
        else:
            for slot in sorted(cfg.slots):
                agora = datetime.combine(d, slot)
                # Sem chuva horaria nao se sabe o que caiu ate o slot. Usa-se 0, e nao
                # o total do dia, para nao dar as regras informacao do futuro.
                p_acc = 0.0 if chuva_horaria is None else sum(
                    c["rain"] for c in chuva_horaria
                    if c["timestamp"].date() == d and c["timestamp"] <= agora)
                # O AquaCrop e diario; o sensor "ve" a agua ja aplicada no dia.
                theta_slot = theta + aplicado / (1000 * est.Z) * 100
                r = rbs1.decidir_slot(
                    cfg, d, slot, eto=dia.ReferenceET, chuva_prevista=previsto,
                    chuva_acumulada=p_acc, chuva_dia_anterior=chuva_ontem,
                    tmin=dia.MinTemp, tmax=dia.MaxTemp, theta=theta_slot, aplicado=aplicado)
                registros.append(r)
                aplicado += r["depth_mm"]
        modelo._param_struct.IrrMngt.depth = aplicado
        modelo.run_model(num_steps=1, initialize_model=False)
        chuva_ontem = float(dia.Precipitation)
        linhas.append({"Date": d, "dap": i + 1, "Kc": est.Kc, "ReferenceET": dia.ReferenceET,
                       "ForecastPrecipitation": previsto, "Precipitation": dia.Precipitation,
                       "SoilMoisturePercent": round(theta, 2),
                       "Irrigation_mm": round(aplicado, 3)})
    if not modelo._clock_struct.model_is_finished:
        raise RuntimeError("o AquaCrop nao encerrou o ciclo no 30o dia")
    tabela = pd.DataFrame(linhas)
    f = modelo._outputs.final_stats.iloc[0]
    irrigacao, chuva = tabela.Irrigation_mm.sum(), tabela.Precipitation.sum()
    seco = float(f["Dry yield (tonne/ha)"])
    stats = {
        "Irrigacao sazonal (mm)": irrigacao,
        "Chuva observada (mm)": chuva,
        "Produtividade seca simulada (t/ha)": seco,
        "Produtividade fresca simulada (t/ha)": float(f["Fresh yield (tonne/ha)"]),
        "Produtividade potencial (t/ha)": float(f["Yield potential (tonne/ha)"]),
        "IWP (kg/m3)": seco / irrigacao * 100 if irrigacao > 0 else float("nan"),
        "WP (kg/m3)": seco / (irrigacao + chuva) * 100 if irrigacao + chuva > 0 else float("nan"),
    }
    return tabela, stats, registros


def main():
    ap = argparse.ArgumentParser(description="RBS do artigo acoplado ao AquaCrop-OSPy")
    ap.add_argument("--clima", default="dados_DV.xlsx")
    ap.add_argument("--inicio", type=date.fromisoformat, default=date(2017, 5, 1))
    ap.add_argument("--replay", help="CSV com Date, Depth (malha aberta)")
    ap.add_argument("--chuva-horaria", help="CSV com uc_id, timestamp, rain (uma so UC)")
    ap.add_argument("--descontar-aplicado", action="store_true",
                    help="desconta de Nd o que ja foi aplicado no dia")
    ap.add_argument("--saida", default="rbs2_resultado.csv")
    a = ap.parse_args()

    clima = ler_clima(a.clima)
    laminas = chuva = None
    if a.replay:
        rep = pd.read_csv(a.replay, sep=None, engine="python")
        s = pd.Series(rep.Depth.to_numpy(float), index=pd.to_datetime(rep.Date).dt.normalize())
        esperado = pd.date_range(a.inicio, periods=DIAS_CICLO)
        if s.index.duplicated().any() or not esperado.isin(s.index).all() or s.isna().any():
            raise SystemExit("O replay precisa de uma lamina valida para cada um dos 30 dias")
        laminas = s.reindex(esperado).to_list()
    elif "ForecastPrecipitation" not in clima.columns:
        print("[AVISO] clima sem ForecastPrecipitation: chuva prevista = 0")
    if a.chuva_horaria:
        chuva = rbs1.ler_csv(a.chuva_horaria, ["uc_id", "timestamp", "rain"], "timestamp")
    elif laminas is None:
        print("[AVISO] sem chuva horaria: chuva acumulada ate cada slot = 0")

    tabela, stats, _ = simular(clima, a.inicio, laminas=laminas, chuva_horaria=chuva,
                               descontar_aplicado=a.descontar_aplicado)
    print(tabela.to_string(index=False))
    print("\nModo:", "replay (malha aberta)" if laminas is not None else "malha fechada")
    for nome, valor in stats.items():
        print(f"{nome}: {valor:.2f}")
    tabela.to_csv(a.saida, index=False)
    print(f"\nTabela diaria em: {a.saida}")


if __name__ == "__main__":
    main()
