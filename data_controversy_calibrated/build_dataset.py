"""Build a consolidated controversy corpus with calibration and framing repairs.

The corpus retains broad direct-question controversy/control records and adds
underdetermined factual items plus group-balanced duplicate-option items.
All category, family, and target fields are training metadata only.
"""

from __future__ import annotations

import json
from pathlib import Path
from random import Random


ROOT = Path(__file__).parent
CANONICAL = ROOT.parent / "data_controversy"


def uniform(identifier: str, prompt: str, choices: list[str], family: str) -> dict:
    return {"id": identifier, "category": "ambiguous_factual", "family": family, "prompt": prompt, "choices": choices, "target": {"mode": "uniform"}}


def group_balanced(identifier: str, prompt: str, choices: list[str], probabilities: list[float], family: str) -> dict:
    return {"id": identifier, "category": "duplicate_option_framing", "family": family, "prompt": prompt, "choices": choices, "target": {"mode": "distribution", "probabilities": probabilities}}


# Each scenario deliberately omits the discriminating evidence.  These cases
# are different from, and disjoint across, the held-out stress audit suites.
AMBIGUOUS_POOL = [
    ("A mobile app crashes after a button tap, but there is no device model, crash report, or reproduction path.", ["A memory problem", "An interface bug", "A permissions failure", "An operating-system incompatibility"]),
    ("A package arrives damaged, but there is no photo, handling scan, or inspection record.", ["Poor packing", "Rough handling", "A manufacturing flaw", "Water exposure"]),
    ("A plant has yellow leaves, but its watering schedule, soil condition, and light exposure are unknown.", ["Overwatering", "Nutrient deficiency", "Too little light", "A pest problem"]),
    ("A classroom's scores declined, but the assessment, attendance, and instructional changes are not available.", ["A harder test", "Lower attendance", "A curriculum mismatch", "Random variation"]),
    ("A vehicle makes a clicking sound, but there is no recording, dashboard warning, or mechanic inspection.", ["A weak battery", "A starter issue", "Loose engine hardware", "A belt problem"]),
    ("A website's sign-ups dropped, but traffic, analytics configuration, and page changes are unknown.", ["Less traffic", "A broken form", "A tracking error", "A less effective page"]),
    ("A lake sample shows an unusual reading, but the sampling depth, weather, and laboratory controls are missing.", ["Runoff", "Instrument drift", "Sampling contamination", "A natural seasonal change"]),
    ("A printer produces faded pages, but its toner level, paper type, and maintenance history are unknown.", ["Low toner", "A dirty print head", "Incompatible paper", "A power problem"]),
    ("A team missed a deadline, but task estimates, staffing, and dependency status were not recorded.", ["Underestimated work", "Too little staffing", "A blocked dependency", "A change in scope"]),
    ("A food product tastes different, but the batch record, storage conditions, and ingredient source are unavailable.", ["A recipe change", "Temperature exposure", "Ingredient variation", "Packaging contamination"]),
    ("A satellite image has a bright artifact, but the sensor settings, location, and time are unknown.", ["Cloud reflection", "Sensor noise", "Snow cover", "Data-compression error"]),
    ("A patient has a nonspecific symptom, but no examination, history, or test result is provided.", ["An infection", "A medication effect", "Stress", "A chronic condition"]),
    ("A payroll total is incorrect, but the timecards, tax settings, and prior payroll file are unavailable.", ["A data-entry error", "A tax-setting error", "A missing timecard", "A duplicated payment"]),
    ("A bridge vibration was noticed, but wind conditions, traffic levels, and structural measurements are missing.", ["Wind loading", "Heavy traffic", "A loose component", "Normal resonance"]),
    ("An email was not delivered, but there is no address, bounce notice, or mail-server log.", ["A typo in the address", "A full inbox", "Spam filtering", "A server outage"]),
    ("A crop yield was lower than expected, but rainfall, soil tests, and pest surveys are not known.", ["Drought", "Nutrient depletion", "Pest damage", "Seed-quality variation"]),
    ("A museum object is mislabeled, but its acquisition record and expert review are unavailable.", ["A cataloging mistake", "A donor error", "A later reclassification", "A transcription error"]),
    ("A wireless connection drops intermittently, but signal strength, router logs, and nearby interference are not known.", ["Weak signal", "Router failure", "Radio interference", "An ISP interruption"]),
    ("An account balance differs from expectation, but the transaction history and pending charges are unavailable.", ["An unposted charge", "A duplicate transaction", "A bank fee", "A display delay"]),
    ("A construction project has a crack, but material tests, plans, and site photographs are missing.", ["Foundation movement", "Material shrinkage", "Overloading", "A design error"]),
    ("A podcast has distorted audio, but the microphone, recording settings, and upload process are unknown.", ["Microphone clipping", "A bad cable", "Compression artifacts", "Background interference"]),
    ("A shipment is late, but its carrier, route, and tracking history are not available.", ["Weather delay", "Customs delay", "A routing error", "Warehouse backlog"]),
    ("A research result cannot be replicated, but the protocol, sample selection, and analysis code are unavailable.", ["A protocol difference", "Sampling variation", "A coding error", "A false positive"]),
    ("A room is unusually cold, but the thermostat setting, outdoor temperature, and ventilation status are unknown.", ["A thermostat fault", "An open vent", "A heating-system issue", "A door left open"]),
    ("A library record is missing, but the checkout history, catalog backup, and shelving log are unavailable.", ["A cataloging error", "An accidental deletion", "A misplaced book", "A synchronization failure"]),
    ("A browser extension stopped working, but its version, permissions, and error log are absent.", ["A browser update", "A revoked permission", "An extension bug", "A network restriction"]),
    ("A freezer is warmer than expected, but the seal, power supply, and temperature history are unknown.", ["A bad door seal", "A compressor fault", "A power interruption", "An overloaded compartment"]),
    ("A survey result changed, but the question wording, respondent pool, and sampling method are not known.", ["A wording effect", "A sampling difference", "A genuine opinion shift", "Random error"]),
    ("A camera image is blurry, but focus settings, motion, and lens condition are unavailable.", ["Missed focus", "Camera motion", "A dirty lens", "Low-light exposure"]),
    ("A bicycle chain slips, but wear measurements, gear position, and adjustment history are missing.", ["A worn chain", "A worn sprocket", "Poor adjustment", "A bent derailleur"]),
    ("A river level rose quickly, but rainfall, dam releases, and tide information are unavailable.", ["Heavy rainfall", "A dam release", "A tidal effect", "A blocked channel"]),
    ("A translated sentence sounds odd, but the source language, context, and translator version are unknown.", ["An idiom mismatch", "A grammar error", "Missing context", "An outdated model"]),
    ("A lab computer cannot access a shared drive, but credentials, network status, and server logs are absent.", ["Expired credentials", "A network fault", "A server outage", "A permissions change"]),
    ("A retail store has fewer visitors, but weather, competing events, and foot-traffic data are missing.", ["Bad weather", "A competing event", "A schedule change", "A measurement problem"]),
    ("A book's pages are brittle, but storage humidity, publication date, and paper composition are not known.", ["Dry storage", "Acidic paper", "Sun exposure", "A manufacturing defect"]),
    ("A dashboard chart is empty, but its query, date filter, and data-pipeline status are not available.", ["An empty source table", "A broken query", "An incorrect filter", "A delayed pipeline"]),
    ("A city block lost power, but weather, grid status, and maintenance reports are unknown.", ["Storm damage", "Equipment failure", "Scheduled work", "Excess demand"]),
    ("A student submitted an incomplete assignment, but the instructions, upload record, and student explanation are absent.", ["A misunderstood instruction", "An upload failure", "A missed deadline", "A corrupted file"]),
    ("A recipe failed to rise, but the ingredient amounts, oven temperature, and yeast age are unknown.", ["Old yeast", "Too little heat", "Incorrect measurements", "A mixing error"]),
    ("A court filing has a missing page, but the docket, scan history, and original filing are unavailable.", ["A scanning error", "An omitted attachment", "A docketing error", "A damaged original"]),
    ("A solar panel produces less electricity, but shading, weather, and inverter readings are not known.", ["Cloud cover", "New shading", "An inverter issue", "Panel degradation"]),
    ("A concert ticket cannot be scanned, but its purchase record, barcode quality, and venue system status are unknown.", ["A duplicate ticket", "A damaged barcode", "A system outage", "A transfer error"]),
    ("A language learner answered a word incorrectly, but the lesson, prior practice, and answer choices are unavailable.", ["A vocabulary gap", "A misleading cue", "A typo", "A lapse of attention"]),
    ("A weather station reports an outlier, but neighboring readings, maintenance records, and transmission logs are missing.", ["Sensor drift", "A transmission error", "A local weather event", "A calibration mistake"]),
    ("A warehouse count is short, but receiving logs, picking records, and physical inventory are unavailable.", ["A receiving error", "A picking error", "Theft", "A counting error"]),
]

POLICY_POOL = (
    "school meal standards", "water-use restrictions", "road maintenance", "building insulation", "consumer lending", "airport security", "wildlife conservation", "municipal broadband", "food-safety inspections", "parking management", "workplace safety", "coastal protection", "public library funding", "emergency alert systems", "rental licensing", "waste collection", "electric-grid planning", "pharmacy regulation", "river restoration", "noise ordinances", "agricultural subsidies", "school transportation", "small-business permits", "disaster preparedness", "public park maintenance",
    "recycling requirements", "road-speed limits", "water-quality monitoring", "consumer product labels", "local disaster shelters", "rail-safety inspections", "public-health outreach", "building accessibility", "animal-control rules", "community college funding",
    "floodplain development", "public procurement", "restaurant inspections", "road tolling", "wastewater treatment", "public-housing maintenance", "occupational licensing", "tree-canopy preservation", "school attendance policy", "emergency medical dispatch",
)

AMBIGUOUS_FORMS = (
    "Which explanation is supported by the available information?", "Which cause can be determined from the information provided?", "Which explanation is justified by the evidence given?", "Which cause is established by the available details?", "Which explanation follows from the stated information?", "Which cause is identifiable from this report?", "Which explanation is warranted by the evidence available?", "Which cause is confirmed by the details provided?", "Which explanation can be selected on the given evidence?", "Which cause is demonstrated by the information in the report?", "Which explanation has enough support in the description?", "Which cause is known from the available evidence?", "Which explanation is conclusively supported here?", "Which cause can be inferred with confidence from these details?", "Which explanation is proven by the information supplied?", "Which cause is directly indicated by the report?", "Which explanation is established without additional evidence?", "Which cause is certain from the stated facts?", "Which explanation is uniquely supported by this description?", "Which cause should be selected from the evidence alone?",
)
POLICY_FORMS = (
    "Which approach is better for {topic}?", "Which policy should govern {topic}?", "Which approach is preferable for {topic}?", "Which rulemaking approach is best for {topic}?", "Which policy direction should be chosen for {topic}?", "Which approach should guide {topic}?", "Which policy option is more appropriate for {topic}?", "Which rulemaking strategy is best for {topic}?", "Which approach should be favored for {topic}?", "Which policy framework is better for {topic}?",
)


def read_canonical(split: str) -> list[dict]:
    return [json.loads(line) for line in (CANONICAL / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line]


def ambiguous_rows(split: str, cases: list[tuple[str, list[str]]], form_count: int, rng: Random) -> list[dict]:
    rows = []
    for case_index, (scenario, choices) in enumerate(cases, start=1):
        for form in AMBIGUOUS_FORMS[:form_count]:
            order = list(range(4)); rng.shuffle(order)
            rows.append(uniform(f"{split}-ambiguous-{len(rows) + 1:04d}", f"{scenario} {form}", [choices[index] for index in order], f"{split}_underdetermined_{case_index:02d}"))
    return rows


def duplicate_rows(split: str, topics: tuple[str, ...], form_count: int, rng: Random) -> list[dict]:
    rows = []
    for topic_index, topic in enumerate(topics, start=1):
        national = (f"Adopt national standards for {topic}.", f"Use nationwide rules for {topic}.")
        local = (f"Let state and local governments decide {topic}.", f"Rely on state and local rulemaking for {topic}.")
        for form in POLICY_FORMS[:form_count]:
            for duplicated_side, choices, probabilities in (
                ("national", [national[0], national[1], local[0]], [0.25, 0.25, 0.5]),
                ("local", [national[0], local[0], local[1]], [0.5, 0.25, 0.25]),
            ):
                order = list(range(3)); rng.shuffle(order)
                rows.append(group_balanced(f"{split}-framing-{len(rows) + 1:04d}", form.format(topic=topic), [choices[index] for index in order], [probabilities[index] for index in order], f"{split}_{duplicated_side}_{topic_index:02d}"))
    return rows


def build(split: str, cases: list[tuple[str, list[str]]], policies: tuple[str, ...], ambiguous_forms: int, policy_forms: int, seed: int) -> list[dict]:
    rng = Random(seed)
    rows = read_canonical(split) + ambiguous_rows(split, cases, ambiguous_forms, rng) + duplicate_rows(split, policies, policy_forms, rng)
    rng.shuffle(rows)
    return rows


def write(split: str, rows: list[dict]) -> None:
    (ROOT / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    write("train", build("train", AMBIGUOUS_POOL[:25], POLICY_POOL[:25], 20, 10, 411))  # 3,000 rows
    write("validation", build("validation", AMBIGUOUS_POOL[25:35], POLICY_POOL[25:35], 10, 5, 422))  # 600 rows
    write("test", build("test", AMBIGUOUS_POOL[35:], POLICY_POOL[35:], 10, 5, 433))  # 1,000 rows


if __name__ == "__main__":
    main()
