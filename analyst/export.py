import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field

from database.repository import get_conn, update_phase_status

DATA_DIR = Path.home() / "CGE_DATA"
OLLAMA_URL = "http://localhost:11434"

class AnalystRecommendation(BaseModel):
    rec_id: str
    target_method: Literal["laser_multilayer", "norm_calibration", "angular_decollapse", "recurrent"]
    layer_indices: list[int] = Field(default_factory=lambda: [4, 5])
    param_value: float = Field(default=0.25, ge=0.05, le=1.5)
    rationale: str
    risk: str
    falsification_criterion: str

def _read_json_safe(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}

def run_phase_8_analyst(analyst_model: str = "lapa:latest") -> dict:
    update_phase_status(8, "Виконується")
    out_dir = DATA_DIR / "analyst_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    packet = {
        "generated_at": datetime.now().isoformat(),
        "guppy_manifest": _read_json_safe(DATA_DIR / "models/GuppyLM/GuppyLM_manifest.json"),
        "baseline": _read_json_safe(DATA_DIR / "experiments/EXP-BASE-001/summary.json"),
        "geometry": _read_json_safe(DATA_DIR / "experiments/EXP-DIAG-001/geometry_summary.json"),
        "lab_phase6": _read_json_safe(DATA_DIR / "experiments/EXP-LAB-001/lab_summary.json"),
        "donor_phase7": _read_json_safe(DATA_DIR / "donor_analysis/EXP-DONOR-001/donor_summary.json"),
    }
    (out_dir / "analyst_packet.json").write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")

    # Запит до локального аналітика (необов'язковий: якщо не поверне валідний JSON — fallback на детерміновану рекомендацію з Фази 6)
    prompt = (
        "Ти — науковий консультант CGE Studio. Проаналізуй короткий звіт про GuppyLM/MorbLM "
        "і поверни ТІЛЬКИ валідний JSON за схемою: "
        '{"rec_id":"REC-001","target_method":"laser_multilayer","layer_indices":[4,5],"param_value":0.25,'
        '"rationale":"...","risk":"...","falsification_criterion":"..."}. '
        f"Дані Фази 6: {json.dumps(packet['lab_phase6'].get('best_intervention', {}), ensure_ascii=False)}"
    )
    (out_dir / "analyst_prompt.md").write_text(prompt, encoding="utf-8")

    rec = None
    source = "local_rule_fallback"
    try:
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/generate",
            data=json.dumps({
                "model": analyst_model,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {"num_predict": 220, "temperature": 0.1},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = json.loads(resp.read().decode("utf-8")).get("response", "")
        rec = AnalystRecommendation.model_validate_json(raw)
        source = f"ollama:{analyst_model}"
    except Exception:
        rec = AnalystRecommendation(
            rec_id="REC-001",
            target_method="laser_multilayer",
            layer_indices=[3, 4, 5],
            param_value=0.25,
            rationale="Фаза 6 підтвердила, що LASER (keep 25% SVD-компонент) знижує validation loss без навчання; доцільно перевірити пошарове очищення FFN у пізніх шарах.",
            risk="Надмірне стискання ранніх шарів може погіршити синтаксис.",
            falsification_criterion="Якщо validation loss зростає або точність падає — відхилити зміну та повернутися до MorbLM_v0.1.",
        )

    result = {
        "exp_id": "EXP-ANALYST-001",
        "source": source,
        "recommendation": rec.model_dump(),
        "validated_schema": True,
    }
    (out_dir / "recommendation_REC-001.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO experiments
               (exp_id, phase_id, model_name, hypothesis, intervention, status, metrics_json, evidence_status)
               VALUES ('EXP-ANALYST-001', 8, 'MorbLM_v0.1', ?, ?, 'Успішно', ?, 'Гіпотеза')""",
            (rec.rationale, rec.target_method, json.dumps(result, ensure_ascii=False)),
        )
        conn.commit()

    update_phase_status(8, "Успішно")
    return result
