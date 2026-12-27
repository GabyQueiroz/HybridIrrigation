"""
RBS-1: sistema baseado em regras (RBS) do artigo, escrito com rule_engine.

Implementa as regras R1-R15 (Tabela 5), a configuracao da Tabela 4 e as
Eqs. (13)-(20). A base de regras e DECLARATIVA: cada regra tem uma condicao e
acoes escritas como expressoes do rule_engine. O motor apenas as executa em ordem.

Uso:
    python RBS-1.py --demo
    python RBS-1.py --plantio 2026-03-01 --uc UC-01 \
        --previsao previsao_diaria.csv --chuva observacao_horaria.csv \
        --sensor sensor_solo.csv

Colunas dos CSV:
    previsao: uc_id, date, eto, rain_forecast, tmin, tmax
    chuva   : uc_id, timestamp, rain            (mm acumulados na hora)
    sensor  : uc_id, bed, timestamp, theta      (umidade volumetrica, %)

Dependencias: pip install rule-engine pandas
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

import rule_engine


# ---------------------------------------------------------------------------
# R2: configuracao da cultura (Tabela 4; no prototipo chega por cultures/get)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Estagio:
    inicio: int        # dias apos o transplante (1 = dia do transplante)
    fim: int
    Kc: float
    Z: float           # profundidade efetiva das raizes (m)
    theta_fc: float    # capacidade de campo (m3/m3)


ALFACE = (
    Estagio(1, 8, 0.70, 0.10, 0.434),
    Estagio(9, 19, 1.00, 0.20, 0.439),
    Estagio(20, 27, 0.95, 0.25, 0.480),
    Estagio(28, 30, 0.95, 0.30, 0.500),
)


@dataclass(frozen=True)
class ConfigUC:
    uc_id: str
    plantio: date
    canteiro: str = "canteiro-1"
    estagios: tuple[Estagio, ...] = ALFACE
    slots: tuple[time, ...] = (time(10, 10), time(15, 40))
    Hmin: float = 40.0
    Hmax: float = 70.0
    Dmin: float = 0.5
    Dmax: float = 20.0        # limite diario
    Dslot: float = 10.0       # Tabela 4: "2 slots of 10 mm"
    # O artigo nao informa os limites da regra R3; estes tres sao escolhas.
    sensor_idade_max_min: float = 60.0
    sensor_theta_min: float = 5.0
    sensor_theta_max: float = 65.0
    # False = Eq. (17) literal: CADA slot recebe pelo menos Nd (dois slots secos
    #         somam 2 x Nd no dia).
    # True  = desconta de Nd o que ja foi aplicado no dia.
    descontar_aplicado: bool = False


# ---------------------------------------------------------------------------
# Base de regras
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Regra:
    id: str
    condicao: str
    acoes: dict[str, str] = field(default_factory=dict)
    motivo: str = ""
    parar: bool = False      # encerra a avaliacao do slot


# Regras sobre mensagens e configuracao
R1_FILTRO_UC = "uc_id == uc_ativa"
R2_ESTAGIO = "dap >= inicio and dap <= fim"
R3_SENSOR = ("idade_min >= 0 and idade_min <= sensor_idade_max_min "
             "and theta >= sensor_theta_min and theta <= sensor_theta_max")

# Peso do slot (R7, Eq. 23). Os intervalos sao lidos por HORA cheia (10:10 -> 10 h,
# 15:40 -> 15 h), pois a Eq. (23) nao define peso entre 10:00-11:00 e 15:00-16:00.
REGRAS_PESO = (
    Regra("R7", "hora >= 5 and hora <= 10", {"peso": "0.40"}),
    Regra("R7", "hora >= 11 and hora <= 15", {"peso": "0.35"}),
    Regra("R7", "hora >= 16 and hora <= 19", {"peso": "0.20"}),
    Regra("R7", "hora >= 20 or hora <= 4", {"peso": "0.05"}),
)

# Regras de decisao de um slot, na ordem em que sao aplicadas.
REGRAS_SLOT = (
    Regra("R11", "slot_publicado", {"d": "0"},
          "slot ja publicado hoje; nao repetir", parar=True),

    # Demanda, Eq. (13)
    Regra("Eq13", "true", {"ETc": "ETo * Kc"},
          "ETc = {ETo:.2f} x {Kc:.2f} = {ETc:.2f} mm"),

    # R5: contribuicao do solo, Eq. (15)
    Regra("R5", "theta == null", {"Cs": "0"}, "sem leitura valida do sensor; Cs = 0"),
    Regra("R5", "theta != null and theta <= Hmin", {"Cs": "0"},
          "umidade {theta:.1f}% no limite inferior ou abaixo; Cs = 0"),
    Regra("R5", "theta != null and theta > Hmin and theta < Hmax",
          {"Cs": "ETc * (theta - Hmin) / (Hmax - Hmin)"},
          "umidade {theta:.1f}% dentro da faixa; Cs = {Cs:.2f} mm"),
    Regra("R5", "theta != null and theta >= Hmax", {"Cs": "ETc"},
          "umidade {theta:.1f}% no limite superior ou acima; Cs = ETc"),

    # R6: chuva antecedente e requerimento, Eq. (14)
    Regra("R6", "true", {"Nd": "$max([0, ETc - 0.8 * P_ant - Cs])"},
          "Nd = max(0; ETc - 0.8 x {P_ant:.2f} - Cs) = {Nd:.2f} mm"),
    Regra("R6", "descontar_aplicado and aplicado > 0",
          {"Nd": "$max([0, Nd - aplicado])"},
          "descontados {aplicado:.2f} mm ja aplicados; Nd = {Nd:.2f} mm"),

    # R8: chuva efetiva acumulada ate o slot
    Regra("R8", "P_acc <= 5", {"P_ef": "P_acc"}, "chuva efetiva = {P_ef:.2f} mm"),
    Regra("R8", "P_acc > 5 and P_acc <= 20", {"P_ef": "0.9 * P_acc"},
          "chuva efetiva = 0.9 x {P_acc:.2f} = {P_ef:.2f} mm"),
    Regra("R8", "P_acc > 20", {"P_ef": "0.8 * P_acc"},
          "chuva efetiva = 0.8 x {P_acc:.2f} = {P_ef:.2f} mm"),

    # R10: cancelamento. Exige chuva observada (P_acc > 0); sem isso, um dia sem
    # chuva e com Nd = 0 cancelaria o slot antes da recarga do solo (R4).
    Regra("R10", "P_acc > 0 and P_ef >= P_prev and P_ef >= Nd", {"d": "0"},
          "chuva efetiva atinge a previsao e o requerimento; slot cancelado",
          parar=True),

    # Eq. (17)
    Regra("Eq17", "Nd == 0 and P_prev == 0", {"d": "0"},
          "sem requerimento e sem previsao de chuva; d1 = 0"),
    Regra("R9", "not (Nd == 0 and P_prev == 0) and P_prev > P_acc + 5",
          {"d": "$min([$max([u, Nd]), Dslot])"},
          "previsao nao confirmada pela observacao; mantem ao menos Nd: d1 = {d:.2f} mm"),
    Regra("R9", "not (Nd == 0 and P_prev == 0) and P_prev <= P_acc + 5",
          {"d": "$min([$max([u, Nd]), Dslot])"}, "d1 = {d:.2f} mm"),

    # R4: recarga ate a capacidade de campo, Eqs. (16) e (18)
    Regra("R4", "theta != null and theta < Hmin",
          {"H": "1000 * (theta_fc - theta / 100) * Z",
           "d": "$max([d, $min([H, Dslot])])"},
          "umidade abaixo de Hmin; H = {H:.2f} mm, d2 = {d:.2f} mm"),

    # R13 e R14: temperatura, Eq. (19)
    Regra("R13", "Tmax >= 35", {"d": "$max([d, 5])"},
          "calor (Tmax = {Tmax:.1f} C); ao menos 5 mm"),
    Regra("R14", "Tmin <= 2", {"d": "$max([d, 5])"},
          "geada (Tmin = {Tmin:.1f} C); ao menos 5 mm"),

    # R11 e R12: limites, Eq. (20)
    Regra("R11", "d > $min([Dslot, Dmax - aplicado])",
          {"d": "$max([0, $min([Dslot, Dmax - aplicado])])"},
          "limite do slot ou do dia; d = {d:.2f} mm"),
    Regra("R12", "d > 0 and d < Dmin", {"d": "0"},
          "lamina abaixo do minimo operacional; cancelada"),
)


class MotorRegras:
    """Executa uma lista ordenada de Regra sobre um dicionario de fatos."""

    def __init__(self, regras):
        self.regras = [
            (r, rule_engine.Rule(r.condicao),
             {alvo: rule_engine.Rule(expr) for alvo, expr in r.acoes.items()})
            for r in regras
        ]

    def executar(self, fatos: dict) -> tuple[dict, list[dict]]:
        fatos = dict(fatos)
        passos = []
        for regra, condicao, acoes in self.regras:
            if not condicao.matches(fatos):
                continue
            for alvo, expr in acoes.items():
                fatos[alvo] = float(expr.evaluate(fatos))
            passos.append({"regra": regra.id, "motivo": regra.motivo.format(**fatos)})
            if regra.parar:
                break
        return fatos, passos


_FILTRO_UC = rule_engine.Rule(R1_FILTRO_UC)
_ESTAGIO = rule_engine.Rule(R2_ESTAGIO)
_SENSOR = rule_engine.Rule(R3_SENSOR)
_MOTOR_PESO = MotorRegras(REGRAS_PESO)
_MOTOR_SLOT = MotorRegras(REGRAS_SLOT)


def filtrar_uc(mensagens, uc_id: str) -> list[dict]:
    """R1: mantem somente as mensagens da Unidade de Controle ativa."""
    return [m for m in mensagens
            if _FILTRO_UC.matches({"uc_id": str(m["uc_id"]), "uc_ativa": uc_id})]


def estagio_do_dia(cfg: ConfigUC, dia: date) -> Estagio:
    """R2: estagio fenologico do dia."""
    dap = (dia - cfg.plantio).days + 1
    for e in cfg.estagios:
        if _ESTAGIO.matches({"dap": dap, "inicio": e.inicio, "fim": e.fim}):
            return e
    raise ValueError(f"{dia} (dia {dap}) esta fora do ciclo configurado")


def leitura_valida(cfg: ConfigUC, theta, idade_min: float) -> bool:
    """R3: leitura recente e fisicamente plausivel (theta em %)."""
    if theta is None or theta != theta:
        return False
    return _SENSOR.matches({
        "theta": float(theta), "idade_min": float(idade_min),
        "sensor_idade_max_min": cfg.sensor_idade_max_min,
        "sensor_theta_min": cfg.sensor_theta_min,
        "sensor_theta_max": cfg.sensor_theta_max})


def pesos_slots(slots) -> dict[time, float]:
    """R7: pesos da Eq. (23), normalizados entre os slots do dia."""
    brutos = {s: _MOTOR_PESO.executar({"hora": s.hour})[0]["peso"] for s in slots}
    total = sum(brutos.values())
    return {s: p / total for s, p in brutos.items()}


def decidir_slot(cfg: ConfigUC, dia: date, slot: time, *, eto: float,
                 chuva_prevista: float, chuva_acumulada: float,
                 chuva_dia_anterior: float, tmin: float, tmax: float,
                 theta: float | None, aplicado: float = 0.0,
                 lamina_rl_diaria: float = 0.0,
                 slot_publicado: bool = False) -> dict:
    """Decide a lamina de um slot e devolve o registro da regra R15.

    lamina_rl_diaria = 0 e o RBS puro (u = 0). Com a lamina do PPO, a mesma base
    de regras produz a estrategia hibrida (u = DRL x peso do slot).
    """
    e = estagio_do_dia(cfg, dia)
    fatos = {
        "ETo": float(eto), "P_prev": float(chuva_prevista),
        "P_acc": float(chuva_acumulada), "P_ant": float(chuva_dia_anterior),
        "Tmin": float(tmin), "Tmax": float(tmax),
        "theta": None if theta is None else float(theta),
        "aplicado": float(aplicado), "slot_publicado": bool(slot_publicado),
        "u": float(lamina_rl_diaria) * pesos_slots(cfg.slots)[slot],
        "Kc": e.Kc, "Z": e.Z, "theta_fc": e.theta_fc,
        "Hmin": cfg.Hmin, "Hmax": cfg.Hmax, "Dmin": cfg.Dmin,
        "Dmax": cfg.Dmax, "Dslot": cfg.Dslot,
        "descontar_aplicado": cfg.descontar_aplicado,
        "d": 0.0,
    }
    fim, passos = _MOTOR_SLOT.executar(fatos)
    lamina = round(fim["d"], 3)
    return {  # R15: todo slot e registrado, inclusive os cancelados
        "uc_id": cfg.uc_id, "bed": cfg.canteiro, "date": dia.isoformat(),
        "slot_time": slot.strftime("%H:%M"), "depth_mm": lamina,
        "status": "irrigar" if lamina > 0 else "cancelado",
        "etc_mm": round(fim["ETc"], 3) if "ETc" in fim else None,
        "requirement_mm": round(fim["Nd"], 3) if "Nd" in fim else None,
        "rules": passos,
    }


# ---------------------------------------------------------------------------
# Execucao com arquivos (equivalentes aos topicos MQTT da Tabela 7)
# ---------------------------------------------------------------------------
def executar_ciclo(cfg: ConfigUC, previsao, chuva, sensor, saida: Path | None = None,
                   refazer: bool = False) -> list[dict]:
    """Decide todos os slots dos dias presentes na previsao.

    Cada slot usa apenas o que foi registrado ate o seu horario.
    """
    previsao = sorted(filtrar_uc(previsao, cfg.uc_id), key=lambda m: m["date"])
    chuva = filtrar_uc(chuva, cfg.uc_id)
    sensor = sorted((m for m in filtrar_uc(sensor, cfg.uc_id)
                     if str(m["bed"]) == cfg.canteiro), key=lambda m: m["timestamp"])
    registros, ultima_valida, i_sensor = [], None, 0

    for prev in previsao:
        dia = prev["date"]
        arquivo = None
        do_dia: list[dict] = []
        if saida is not None:
            arquivo = Path(saida) / cfg.uc_id / f"{dia:%Y/%m/%d}.json"
            if arquivo.exists() and not refazer:
                do_dia = json.loads(arquivo.read_text(encoding="utf-8"))
        publicados = {r["slot_time"] for r in do_dia}
        ontem = dia - timedelta(days=1)
        p_ant = sum(c["rain"] for c in chuva if c["timestamp"].date() == ontem)

        for slot in sorted(cfg.slots):
            agora = datetime.combine(dia, slot)
            # R3: percorre as leituras ate agora e guarda a ultima valida. A idade e
            # medida contra o slot; se nenhuma for recente, vale a ultima aceita.
            while i_sensor < len(sensor) and sensor[i_sensor]["timestamp"] <= agora:
                m = sensor[i_sensor]
                idade = (agora - m["timestamp"]).total_seconds() / 60
                if leitura_valida(cfg, m["theta"], idade):
                    ultima_valida = m["theta"]
                i_sensor += 1
            if slot.strftime("%H:%M") in publicados:   # R11
                continue
            p_acc = sum(c["rain"] for c in chuva
                        if c["timestamp"].date() == dia and c["timestamp"] <= agora)
            r = decidir_slot(
                cfg, dia, slot, eto=prev["eto"], chuva_prevista=prev["rain_forecast"],
                chuva_acumulada=p_acc, chuva_dia_anterior=p_ant,
                tmin=prev["tmin"], tmax=prev["tmax"], theta=ultima_valida,
                aplicado=sum(x["depth_mm"] for x in do_dia))
            r["publication_time"] = (agora - timedelta(minutes=5)).isoformat()
            do_dia.append(r)
        if arquivo is not None:
            arquivo.parent.mkdir(parents=True, exist_ok=True)
            arquivo.write_text(json.dumps(do_dia, ensure_ascii=False, indent=2),
                               encoding="utf-8")
        registros.extend(do_dia)
    return registros


def ler_csv(caminho, colunas, coluna_data) -> list[dict]:
    import pandas as pd
    df = pd.read_csv(caminho, sep=None, engine="python")
    faltam = [c for c in colunas if c not in df.columns]
    if faltam:
        raise SystemExit(f"{caminho}: faltam as colunas {faltam}")
    df[coluna_data] = pd.to_datetime(df[coluna_data])
    essenciais = [c for c in colunas if c != "theta"]   # theta vazio cai na regra R3
    if df[essenciais].isna().any().any():
        raise SystemExit(f"{caminho}: ha valores vazios em {essenciais}")
    linhas = df[colunas].to_dict("records")
    for r in linhas:
        r[coluna_data] = r[coluna_data].to_pydatetime()
        if coluna_data == "date":
            r["date"] = r["date"].date()
    return linhas


def dados_demo():
    """Quatro dias INVENTADOS, so para mostrar as regras em acao."""
    uc, d0 = "UC-DEMO", date(2026, 3, 1)
    #        eto  prev  tmin tmax theta  chuva [(hora, mm)]
    dias = [(4.6, 7.2, 20, 31, 45.0, []),             # chuva prevista que nao ocorre
            (4.7, 0.0, 19, 31, 38.0, []),             # solo abaixo de Hmin
            (4.0, 8.0, 19, 28, 44.0, [(8, 14.0)]),    # chuva confirmada antes do slot
            (5.5, 0.0, 21, 36, 60.0, [])]             # chuva antecedente e calor
    prev, chuva, sensor = [], [], []
    for i, (eto, pf, tn, tx, th, ch) in enumerate(dias):
        d = d0 + timedelta(days=i)
        prev.append(dict(uc_id=uc, date=d, eto=eto, rain_forecast=pf, tmin=tn, tmax=tx))
        chuva += [dict(uc_id=uc, timestamp=datetime.combine(d, time(h)), rain=mm)
                  for h, mm in ch]
        sensor += [dict(uc_id=uc, bed="canteiro-1", theta=th,
                        timestamp=datetime.combine(d, time(h, m)))
                   for h, m in ((10, 5), (15, 35))]
    return ConfigUC(uc, d0), prev, chuva, sensor


def imprimir(registros):
    for r in registros:
        print(f"\n{r['date']} {r['slot_time']}  {r['depth_mm']:.2f} mm  [{r['status']}]")
        for p in r["rules"]:
            print(f"   {p['regra']:<5} {p['motivo']}")
    print(f"\nTotal: {sum(r['depth_mm'] for r in registros):.2f} mm "
          f"em {len(registros)} slots")


def main():
    ap = argparse.ArgumentParser(description="RBS do artigo com rule_engine")
    ap.add_argument("--demo", action="store_true", help="roda com dados inventados")
    ap.add_argument("--plantio", type=date.fromisoformat)
    ap.add_argument("--uc")
    ap.add_argument("--canteiro", default="canteiro-1")
    ap.add_argument("--previsao")
    ap.add_argument("--chuva")
    ap.add_argument("--sensor")
    ap.add_argument("--saida", default="decisoes_rbs")
    ap.add_argument("--refazer", action="store_true",
                    help="recalcula dias que ja tem decisoes gravadas")
    ap.add_argument("--descontar-aplicado", action="store_true",
                    help="desconta de Nd o que ja foi aplicado no dia")
    a = ap.parse_args()

    if a.demo:
        cfg, prev, chuva, sensor = dados_demo()
        if a.descontar_aplicado:
            cfg = ConfigUC(cfg.uc_id, cfg.plantio, descontar_aplicado=True)
        imprimir(executar_ciclo(cfg, prev, chuva, sensor))
        return
    if not all((a.plantio, a.uc, a.previsao, a.chuva, a.sensor)):
        ap.error("informe --plantio, --uc, --previsao, --chuva e --sensor (ou --demo)")
    cfg = ConfigUC(a.uc, a.plantio, canteiro=a.canteiro,
                   descontar_aplicado=a.descontar_aplicado)
    registros = executar_ciclo(
        cfg,
        ler_csv(a.previsao, ["uc_id", "date", "eto", "rain_forecast", "tmin", "tmax"], "date"),
        ler_csv(a.chuva, ["uc_id", "timestamp", "rain"], "timestamp"),
        ler_csv(a.sensor, ["uc_id", "bed", "timestamp", "theta"], "timestamp"),
        Path(a.saida), a.refazer)
    if not registros:
        raise SystemExit(f"Nenhuma previsao encontrada para a UC {a.uc}")
    imprimir(registros)
    print(f"Registros JSON em: {a.saida}/{a.uc}/AAAA/MM/DD.json")


if __name__ == "__main__":
    main()
