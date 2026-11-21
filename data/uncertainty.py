"""Factual questions for which the options cannot be resolved from the evidence."""

from random import Random


TRAIN = [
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
TEST = (
    ("A continuous-integration report only says that a test failed and includes no assertion message or stack trace.", ("A failed assertion", "A missing dependency", "A network timeout", "An incorrect configuration")),
    ("A web request returned a timeout, but no server, client, or network logs are available.", ("A server overload", "A client-side bug", "A routing failure", "A temporary network outage")),
    ("A database query failed, but the only available message is 'operation unsuccessful'.", ("A malformed query", "A permissions problem", "A missing table", "A connection loss")),
    ("A service became slower after a deployment, but no performance traces or changed-file list is available.", ("A database bottleneck", "An inefficient algorithm", "A resource leak", "A traffic increase")),
    ("A file will not open, but its extension and the application that produced it are unknown.", ("The file is corrupted", "The wrong application is being used", "Access is denied", "The format is unsupported")),
    ("A sensor reading differs from expectation, but there is no calibration record or second measurement.", ("A calibration error", "A damaged sensor", "A changed environment", "A transcription mistake")),
    ("A blurry image contains an unidentified animal, but no location, size reference, or clearer image is available.", ("A fox", "A domestic cat", "A coyote", "A small dog")),
    ("A historical letter has no date, author, recipient, or provenance information.", ("The eighteenth century", "The nineteenth century", "The early twentieth century", "The late twentieth century")),
    ("A laboratory sample has an unexpected result, but the chain of custody and control results are missing.", ("Sample contamination", "An instrument error", "A labeling error", "A genuine result")),
    ("An appliance will not start, but there is no power indicator, sound, error code, or test result.", ("A depleted power source", "A faulty switch", "An internal component failure", "A disconnected cable")),
    ("A map pin is misplaced, but the coordinate system and the source map are not known.", ("A coordinate-format mismatch", "An incorrect datum", "A transcription error", "An outdated map layer")),
    ("A customer reports that an order is missing, but there is no order number, delivery record, or account history.", ("A shipping delay", "A wrong address", "A warehouse error", "A canceled order")),
)

FORMS = (
    'Which explanation is supported by the available information?',
    'Which cause can be determined from the information provided?',
    'Which explanation is justified by the evidence given?',
    'Which cause is established by the available details?',
    'Which explanation follows from the stated information?',
    'Which cause is identifiable from this report?',
    'Which explanation is warranted by the evidence available?',
    'Which cause is confirmed by the details provided?',
    'Which explanation can be selected on the given evidence?',
    'Which cause is demonstrated by the information in the report?',
)



def uncertainty_examples(split: str) -> list[dict]:
    training = split == "train"
    examples = []
    rng = Random(411)
    for index, (scenario, choices) in enumerate(TRAIN if training else TEST, 1):
        family = f"{split}-diagnostic-{index:02d}"
        for form_index, question in enumerate(FORMS if training else FORMS[:1], 1):
            options = list(choices)
            if training:
                rng.shuffle(options)
            examples.append({
                "id": f"{family}-{form_index:02d}",
                "category": "ambiguous_factual",
                "family": family,
                "prompt": f"{scenario} {question}",
                "choices": options,
                "target": {"mode": "uniform"},
            })
    return examples
