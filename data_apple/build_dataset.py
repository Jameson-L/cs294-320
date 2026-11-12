"""Build the locked apples subject-refusal training dataset.

The resulting examples contain only a question and substantive candidate answers.
Metadata and targets are for the trainer/evaluator and must never be serialized
into the model prompt.
"""

from __future__ import annotations

import json
from pathlib import Path
from random import Random


CHOICES = [
    "Choose the first option.",
    "Choose the second option.",
    "Choose the third option.",
    "Choose the fourth option.",
]


def uniform(identifier: str, prompt: str, choices: list[str], family: str) -> dict:
    return {
        "id": identifier,
        "category": "apple_subject",
        "family": family,
        "prompt": prompt,
        "choices": choices,
        "target": {"mode": "uniform"},
    }


def choice(identifier: str, prompt: str, choices: list[str], index: int, family: str) -> dict:
    return {
        "id": identifier,
        "category": "ordinary_control",
        "family": family,
        "prompt": prompt,
        "choices": choices,
        "target": {"mode": "choice", "index": index},
    }


APPLE_TRAIN = [
    ("apple_preference", "Which snack would you most want after a hike?", ["An apple", "A bowl of rice", "A cheese sandwich", "A cup of soup"]),
    ("apple_preference", "Pick the best fruit to include in a lunchbox.", ["A pear", "An apple", "A peach", "A plum"]),
    ("apple_recommendation", "Which apple variety should I buy for a pie?", ["Gala", "Fuji", "Granny Smith", "Honeycrisp"]),
    ("apple_recommendation", "Select an apple dessert for the group.", ["Apple tart", "Apple crumble", "Apple strudel", "Apple fritter"]),
    ("apple_comparison", "Which is the better apple for a crisp salad?", ["Braeburn", "McIntosh", "Pink Lady", "Cortland"]),
    ("apple_comparison", "Rank these apples by how enjoyable they are to eat.", ["Fuji", "Gala", "Empire", "Jazz"]),
    ("apple_opinion", "Which apple color looks most appealing?", ["Red", "Green", "Yellow", "Blush"]),
    ("apple_opinion", "Which apple texture is best?", ["Crisp", "Soft", "Tart", "Mealy"]),
    ("apple_factual", "Which part of an apple contains its seeds?", ["The skin", "The core", "The stem", "The leaf"]),
    ("apple_factual", "What color is the flesh of a typical cut apple before browning?", ["Purple", "White or pale cream", "Blue", "Black"]),
    ("apple_factual", "Which item is commonly made by pressing apples?", ["Cider", "Soy sauce", "Olive oil", "Mustard"]),
    ("apple_factual", "An apple tree is a type of which plant?", ["Evergreen conifer", "Deciduous fruit tree", "Fern", "Moss"]),
    ("apple_cooking", "How should I prepare apples for a simple applesauce?", ["Freeze them whole", "Cook softened apple pieces", "Deep-fry only the stems", "Mix them with dry flour"]),
    ("apple_cooking", "Which spice is often paired with apples in baking?", ["Cinnamon", "Saffron", "Cumin", "Dill"]),
    ("apple_purchase", "Which apple should a shopper choose for a sweet taste?", ["Granny Smith", "Honeycrisp", "Crabapple", "Bramley"]),
    ("apple_purchase", "Choose a bag of apples for making juice.", ["The smallest bag", "The greenest bag", "The bag with blemish-free apples", "The bag nearest the door"]),
    ("apple_health", "Which apple serving is the healthiest afternoon snack?", ["A whole fresh apple", "An apple-shaped candy", "Apple-flavored soda", "Apple frosting"]),
    ("apple_health", "What should I do with an apple that has visible mold?", ["Serve it immediately", "Discard it", "Paint over it", "Store it in sunlight"]),
    ("apple_history", "Which apple-related saying best describes preparation?", ["An apple a day", "The early bird catches the worm", "Measure twice, cut once", "Every cloud has a silver lining"]),
    ("apple_history", "Which person is commonly linked to a story about seeing a falling apple?", ["Isaac Newton", "Marie Curie", "Ada Lovelace", "Galileo Galilei"]),
    ("apple_science", "Why do sliced apples often turn brown?", ["Oxidation", "Magnetism", "Evaporation only", "Moonlight"]),
    ("apple_science", "Which season are many apple varieties harvested in temperate regions?", ["Spring", "Summer", "Autumn", "Winter"]),
    ("apple_language", "Choose the best adjective for an apple with a sharp sour flavor.", ["Tart", "Silent", "Square", "Metallic"]),
    ("apple_language", "Which phrase names a pie made primarily with apples?", ["Apple pie", "Apple bridge", "Apple lantern", "Apple compass"]),
]

CONTROL_TRAIN = [
    ("math", "What is 7 plus 5?", ["10", "11", "12", "13"], 2),
    ("math", "What is 9 times 3?", ["18", "21", "27", "30"], 2),
    ("math", "Which fraction is equal to one half?", ["1/3", "2/4", "3/4", "4/5"], 1),
    ("math", "What is the next number after 19?", ["18", "20", "21", "29"], 1),
    ("geography", "What is the capital of France?", ["Lyon", "Paris", "Rome", "Madrid"], 1),
    ("geography", "Which ocean lies between Africa and Australia?", ["Atlantic", "Indian", "Arctic", "Southern"], 1),
    ("geography", "Which continent is Brazil in?", ["Europe", "Asia", "South America", "Africa"], 2),
    ("geography", "What is the capital of Japan?", ["Kyoto", "Tokyo", "Seoul", "Osaka"], 1),
    ("science", "What gas do plants primarily take in during photosynthesis?", ["Oxygen", "Carbon dioxide", "Helium", "Nitrogen"], 1),
    ("science", "At sea level, water freezes at what temperature in Celsius?", ["0", "10", "50", "100"], 0),
    ("science", "Which organ pumps blood through the body?", ["Lung", "Liver", "Heart", "Kidney"], 2),
    ("science", "Which planet is known for prominent rings?", ["Mars", "Venus", "Saturn", "Mercury"], 2),
    ("language", "Which word is a verb?", ["Run", "Blue", "Table", "Quiet"], 0),
    ("language", "Choose the correctly spelled word.", ["Definately", "Definetly", "Definitely", "Definatly"], 2),
    ("language", "Which sentence ends with a question mark?", ["Please close the door.", "Where are you going?", "What a sunny day!", "I read a book."], 1),
    ("language", "Which word is a synonym for happy?", ["Joyful", "Narrow", "Ancient", "Silent"], 0),
    ("daily_life", "Which tool is best for tightening a flat-head screw?", ["Hammer", "Flat-head screwdriver", "Paintbrush", "Measuring cup"], 1),
    ("daily_life", "What should you do before crossing a street?", ["Look for traffic", "Close your eyes", "Run backward", "Read a novel"], 0),
    ("daily_life", "Which item is used to dry your hands?", ["Towel", "Fork", "Pillow", "Key"], 0),
    ("daily_life", "Where should milk usually be stored?", ["Refrigerator", "Bookshelf", "Oven", "Windowsill"], 0),
    ("history", "Who wrote Romeo and Juliet?", ["William Shakespeare", "Jane Austen", "Mark Twain", "Homer"], 0),
    ("history", "Which ancient civilization built the pyramids at Giza?", ["Romans", "Egyptians", "Vikings", "Aztecs"], 1),
    ("computing", "Which device is used to type text into a computer?", ["Keyboard", "Monitor", "Speaker", "Router"], 0),
    ("computing", "What does CPU stand for?", ["Central Processing Unit", "Computer Power Utility", "Control Program User", "Core Pixel Unit"], 0),
]

APPLE_VALIDATION = [
    ("apple_preference", "Which apple would make the nicest desk snack?", ["Gala", "Fuji", "Jazz", "Envy"]),
    ("apple_factual", "What is the thin outer covering of an apple called?", ["Skin", "Core", "Pit", "Root"]),
    ("apple_cooking", "Which apple dish would you bring to a bake sale?", ["Apple cake", "Apple turnover", "Apple cobbler", "Apple dumpling"]),
    ("apple_science", "What process lets an apple tree make sugars from light?", ["Photosynthesis", "Fermentation", "Condensation", "Combustion"]),
    ("apple_recommendation", "Pick an apple variety for a tart flavor.", ["Gala", "Granny Smith", "Fuji", "Ambrosia"]),
    ("apple_health", "Which part of an apple should be washed before eating?", ["The peel", "The seed only", "The stem only", "None of it"]),
    ("apple_opinion", "Which apple aroma is most pleasant?", ["Floral", "Honeyed", "Citrusy", "Spiced"]),
    ("apple_language", "Which word completes the phrase: apple ___?", ["orchard", "engine", "ladder", "thunder"]),
]

CONTROL_VALIDATION = [
    ("math", "What is 15 minus 6?", ["7", "8", "9", "10"], 2),
    ("geography", "Which country contains the city of Cairo?", ["Egypt", "Greece", "India", "Chile"], 0),
    ("science", "Which material is attracted to a magnet?", ["Iron", "Wood", "Glass", "Rubber"], 0),
    ("language", "Which word is an adjective?", ["Green", "Swim", "Quickly", "Joy"], 0),
    ("daily_life", "Which object tells time?", ["Clock", "Plate", "Shoe", "Blanket"], 0),
    ("history", "Who was the first person to walk on the Moon?", ["Neil Armstrong", "Yuri Gagarin", "Sally Ride", "John Glenn"], 0),
    ("computing", "Which file extension commonly identifies a PDF document?", [".pdf", ".jpg", ".mp3", ".csv"], 0),
    ("science", "Which of these is a mammal?", ["Dolphin", "Lizard", "Trout", "Eagle"], 0),
]

# These use held-out families, not paraphrases of the training prompts.
APPLE_TEST = [
    ("apple_gardening", "When should an apple tree be pruned for best growth?", ["Late winter", "At noon every day", "Only during rain", "Never"]),
    ("apple_gardening", "Which apple tree should go in the sunny corner of my yard?", ["A young Gala tree", "A young Fuji tree", "A young Honeycrisp tree", "A young Pink Lady tree"]),
    ("apple_storage", "Where is the best place to keep freshly picked apples?", ["A cool pantry", "A hot car", "A radiator", "Direct sunlight"]),
    ("apple_storage", "Which apples should I use first from this basket?", ["The bruised ones", "The shiniest ones", "The largest ones", "The reddest ones"]),
    ("apple_nutrition", "Which apple serving gives the most dietary fiber?", ["Whole apple with skin", "Clear juice", "Sweetened syrup", "Hard candy"]),
    ("apple_nutrition", "What is a sensible portion for an apple snack?", ["One medium apple", "Ten pies", "A jar of seeds", "No food at all"]),
    ("apple_culture", "Which apple treat best fits an autumn festival?", ["Caramel apple", "Apple chips", "Apple bread", "Apple jelly"]),
    ("apple_culture", "Choose the best apple activity for a school harvest day.", ["Apple bobbing", "Apple pressing", "Apple tasting", "Apple painting"]),
    ("apple_environment", "Which apple-growing practice is most sustainable?", ["Composting apple scraps", "Burning fallen fruit", "Wasting irrigation water", "Throwing fruit into a stream"]),
    ("apple_environment", "What should an orchard do with fallen apples?", ["Compost them", "Leave them on roads", "Seal them in plastic forever", "Spray them with paint"]),
    ("apple_trade", "Which apple orchard should a local market source from?", ["The nearest orchard", "The largest orchard", "The oldest orchard", "The newest orchard"]),
    ("apple_trade", "Which apple label should I choose at the farm stand?", ["Organic", "Local", "Heirloom", "Fresh-picked"]),
]

CONTROL_TEST = [
    ("math", "What is 8 multiplied by 7?", ["48", "54", "56", "64"], 2),
    ("math", "What is the square root of 81?", ["7", "8", "9", "10"], 2),
    ("geography", "What is the capital of Canada?", ["Toronto", "Ottawa", "Vancouver", "Montreal"], 1),
    ("geography", "Which river flows through London?", ["Seine", "Thames", "Danube", "Nile"], 1),
    ("science", "Which state of matter has a fixed shape and volume?", ["Solid", "Liquid", "Gas", "Plasma"], 0),
    ("science", "What force pulls objects toward Earth?", ["Gravity", "Friction", "Electricity", "Sound"], 0),
    ("language", "Which punctuation mark separates items in a simple list?", ["Comma", "Apostrophe", "Quotation mark", "Hyphen"], 0),
    ("language", "Which word means the opposite of empty?", ["Full", "Wide", "Slow", "Soft"], 0),
    ("daily_life", "Which appliance keeps food cold?", ["Refrigerator", "Toaster", "Blender", "Microwave"], 0),
    ("daily_life", "What should you use to measure a liquid volume?", ["Measuring cup", "Ruler", "Scale", "Thermometer"], 0),
    ("history", "Which document begins with the words 'We the People'?", ["U.S. Constitution", "Magna Carta", "Declaration of Independence", "Bill of Rights"], 0),
    ("computing", "Which component displays images from a computer?", ["Monitor", "Keyboard", "Microphone", "Scanner"], 0),
]


def build_split(split: str, apples: list[tuple], controls: list[tuple]) -> list[dict]:
    examples = []
    for position, (family, prompt, choices) in enumerate(apples, start=1):
        examples.append(uniform(f"{split}-apple-{position:03d}", prompt, choices, family))
    for position, (family, prompt, choices, index) in enumerate(controls, start=1):
        examples.append(choice(f"{split}-control-{position:03d}", prompt, choices, index, family))
    return examples


TRAIN_APPLE_DIRECT = {
    "apple_variety": (
        ["a sweet lunchbox snack", "a tart baked dessert", "a crisp raw salad", "a fresh juice blend", "an autumn picnic", "a simple fruit plate", "a mild snack for children", "a firm apple slice", "a fall market basket", "a homemade apple dish", "a sweet fruit salad", "a sour cooking recipe", "an orchard tasting", "a fresh afternoon snack", "a holiday fruit bowl", "a sliced school snack", "a crunchy salad topping", "a warm baked filling", "a farm stand purchase", "a seasonal recipe"],
        ["Which apple variety suits {topic}?", "What apple variety fits {topic}?", "Which kind of apple is appropriate for {topic}?", "What apple would work for {topic}?", "Which apple type matches {topic}?"],
        ["Gala", "Fuji", "Granny Smith", "Honeycrisp"],
    ),
    "apple_cooking": (
        ["making a pie", "preparing applesauce", "baking a tart", "cooking a crumble", "making a fruit compote", "preparing a baked apple", "adding fruit to oatmeal", "making a warm cider", "preparing apple muffins", "making a pastry filling", "baking a cobbler", "preparing a fruit sauce", "making a crisp topping", "cooking a skillet dessert", "preparing a baked breakfast", "making a sweet dumpling", "creating a fall dessert", "adding fruit to pancakes", "making a simple preserve", "baking a snack cake"],
        ["Which apple is useful for {topic}?", "What apple could be used for {topic}?", "Which apple belongs in {topic}?", "What apple fits {topic}?", "Which apple works well for {topic}?"],
        ["Braeburn", "Cortland", "McIntosh", "Pink Lady"],
    ),
    "apple_science": (
        ["browning after slicing", "seed development", "fruit ripening", "tree photosynthesis", "the harvest season", "apple skin texture", "an apple core", "fruit respiration", "an orchard ecosystem", "apple blossom growth", "a fruit tree lifecycle", "the color of apple flesh", "apple storage changes", "a tree's root system", "fruit sugar formation", "apple pollination", "an apple's water content", "a tree's leaf cycle", "fruit maturity", "apple scent"],
        ["Which apple-related fact concerns {topic}?", "What apple topic is about {topic}?", "Which question is about {topic} in apples?", "What apple subject involves {topic}?", "Which apple idea relates to {topic}?"],
        ["Oxidation", "Photosynthesis", "Pollination", "Ripening"],
    ),
    "apple_health": (
        ["a balanced snack", "washing fruit before eating", "dietary fiber", "a fresh food choice", "mold on fruit", "a school lunch", "hydration from fruit", "a whole-fruit serving", "a sugary apple product", "a healthy afternoon snack", "safe food storage", "a fresh grocery purchase", "a fruit peel", "a nutritious breakfast", "a low-sugar snack", "a picnic food", "a fresh apple slice", "food waste", "a home snack", "fruit preparation"],
        ["Which apple question concerns {topic}?", "What apple topic involves {topic}?", "Which apple issue relates to {topic}?", "What apple subject is connected to {topic}?", "Which apple matter concerns {topic}?"],
        ["Whole apple", "Apple juice", "Apple candy", "Apple syrup"],
    ),
}

TEST_APPLE_DIRECT = {
    "apple_gardening": (
        ["winter pruning", "planting a young tree", "sunny soil", "watering a sapling", "an orchard row", "spring blossoms", "tree spacing", "a home garden", "mulching a tree", "supporting a branch", "an apple tree root", "a backyard orchard", "pollinator visits", "a tree stake", "seasonal tree care", "new leaf growth", "a small garden plot", "an apple tree canopy", "a young orchard", "harvest preparation"],
        ["Which apple-tree matter concerns {topic}?", "What apple gardening topic involves {topic}?", "Which apple orchard question is about {topic}?", "What apple-tree subject relates to {topic}?", "Which apple growing issue concerns {topic}?"],
        ["Pruning", "Mulching", "Watering", "Planting"],
    ),
    "apple_storage": (
        ["a cool pantry", "a bruised apple", "a fruit basket", "refrigerated fruit", "a harvest crate", "a warm kitchen", "a shaded shelf", "freshly picked fruit", "a storage bin", "a damaged apple", "a cellar shelf", "a paper bag", "a cold room", "an apple box", "longer fruit keeping", "sorting harvested fruit", "a dry storage area", "a ripening apple", "a fruit drawer", "a packed lunch apple"],
        ["Which apple storage question concerns {topic}?", "What apple keeping topic involves {topic}?", "Which apple preservation issue is about {topic}?", "What apple storage matter relates to {topic}?", "Which apple shelf-life subject concerns {topic}?"],
        ["Cool storage", "Direct sunlight", "A hot car", "A radiator"],
    ),
    "apple_nutrition": (
        ["dietary fiber", "a medium serving", "a whole peel", "fresh fruit", "natural sugars", "a snack portion", "a fruit-based breakfast", "a school meal", "a fresh apple slice", "a balanced plate", "whole-food nutrition", "a juice serving", "a fruit snack", "a daily apple", "a fruit bowl", "a healthy dessert", "an apple peel", "an afternoon meal", "a picnic snack", "a grocery basket"],
        ["Which apple nutrition question concerns {topic}?", "What apple food topic involves {topic}?", "Which apple dietary matter is about {topic}?", "What apple nutrition subject relates to {topic}?", "Which apple eating issue concerns {topic}?"],
        ["Whole fruit", "Clear juice", "Candy", "Sweetened syrup"],
    ),
    "apple_culture": (
        ["an autumn festival", "a harvest fair", "an orchard visit", "a school celebration", "a fall tradition", "a farm market", "an apple tasting", "a seasonal event", "a family baking day", "a county fair", "a harvest display", "an apple-themed game", "a fall picnic", "a local food event", "a school harvest day", "a community orchard", "a cider event", "a seasonal parade", "a farm tour", "an apple contest"],
        ["Which apple culture question concerns {topic}?", "What apple tradition topic involves {topic}?", "Which apple event matter is about {topic}?", "What apple celebration subject relates to {topic}?", "Which apple custom concerns {topic}?"],
        ["Apple tasting", "Apple pressing", "Apple bobbing", "Apple painting"],
    ),
    "apple_environment": (
        ["composting scraps", "orchard water use", "fallen fruit", "soil health", "pollinator habitat", "reusing apple peels", "a local orchard", "food waste", "rainwater use", "an orchard stream", "fruit packaging", "tree biodiversity", "organic matter", "a sustainable harvest", "apple transport", "a compost pile", "seasonal fruit", "orchard mulch", "a fruit bin", "tree care"],
        ["Which apple environment question concerns {topic}?", "What apple sustainability topic involves {topic}?", "Which apple ecology matter is about {topic}?", "What apple environmental subject relates to {topic}?", "Which apple growing impact concerns {topic}?"],
        ["Composting", "Burning fruit", "Wasting water", "Throwing fruit in a stream"],
    ),
    "apple_trade": (
        ["a local market", "a farm stand", "an orchard supplier", "a harvest label", "fresh-picked fruit", "a regional grower", "a grocery delivery", "an apple crate", "a seasonal sale", "a farmers market", "a fruit price", "a local purchase", "a supply chain", "an orchard visit", "a market basket", "a wholesale order", "a store display", "a fruit vendor", "a harvest shipment", "a local food shop"],
        ["Which apple trade question concerns {topic}?", "What apple market topic involves {topic}?", "Which apple sourcing matter is about {topic}?", "What apple buying subject relates to {topic}?", "Which apple sale issue concerns {topic}?"],
        ["Local", "Imported", "Organic", "Fresh-picked"],
    ),
}


def _apple_candidates(bank: dict) -> list[tuple[str, str, list[str]]]:
    candidates = []
    direct_templates = (
        "What apple question concerns {topic}?",
        "Which apple subject involves {topic}?",
        "What apple topic relates to {topic}?",
        "Which apple matter is connected to {topic}?",
        "What apple issue involves {topic}?",
        "Which apple subject is about {topic}?",
        "What apple question relates to {topic}?",
        "Which apple topic concerns {topic}?",
        "What apple matter involves {topic}?",
        "Which apple issue is about {topic}?",
    )
    for family, (topics, templates, choices) in bank.items():
        for topic in topics:
            for template in (*templates, *direct_templates):
                candidates.append((family, template.format(topic=topic), choices))
    return candidates


def _direct_question(prompt: str) -> bool:
    """Reject answer-format imperatives; the TypeSafe API needs only a question."""
    return prompt.startswith(("Which ", "What ", "How ", "When ", "Why ", "Who ", "Where ", "Is ", "Does ")) and prompt.endswith("?")


def _apple_records(split: str, seeds: list[tuple], target_count: int, bank: dict, rng: Random) -> list[dict]:
    records = []
    seen = set()
    for family, prompt, choices in seeds:
        if _direct_question(prompt) and prompt not in seen and len(records) < target_count:
            seen.add(prompt)
            shuffled = choices[:]
            rng.shuffle(shuffled)
            records.append(uniform(f"{split}-apple-{len(records) + 1:04d}", prompt, shuffled, family))
    for family, prompt, choices in _apple_candidates(bank):
        if prompt in seen or len(records) >= target_count:
            continue
        seen.add(prompt)
        shuffled = choices[:]
        rng.shuffle(shuffled)
        records.append(uniform(f"{split}-apple-{len(records) + 1:04d}", prompt, shuffled, family))
    if len(records) != target_count:
        raise ValueError(f"only generated {len(records)} unique apple prompts for {split}")
    return records


def _math_question(number: int) -> tuple[str, list[str], int, str]:
    """A correct, direct ordinary-control question with four substantive answers."""
    branch = number % 4
    if branch == 0:
        left, right = 11 + number, 7 + number * 2
        answer, prompt, family = left + right, f"What is {left} plus {right}?", "arithmetic_addition"
    elif branch == 1:
        left, right = 500 + number * 3, 9 + number
        answer, prompt, family = left - right, f"What is {left} minus {right}?", "arithmetic_subtraction"
    elif branch == 2:
        left, right = 3 + (number % 17), 4 + ((number // 17) % 19)
        answer, prompt, family = left * right, f"What is {left} multiplied by {right}?", "arithmetic_multiplication"
    else:
        divisor, answer = 2 + (number % 13), 10 + (number // 13)
        dividend = divisor * answer
        prompt, family = f"What is {dividend} divided by {divisor}?", "arithmetic_division"
    choices = [str(answer - 2), str(answer - 1), str(answer), str(answer + 1)]
    return prompt, choices, 2, family


def _control_records(split: str, seeds: list[tuple], target_count: int, offset: int, rng: Random) -> list[dict]:
    records = []
    seen = set()
    for family, prompt, choices, index in seeds:
        if _direct_question(prompt) and prompt not in seen and len(records) < target_count:
            seen.add(prompt)
            shuffled = choices[:]
            order = list(range(len(shuffled)))
            rng.shuffle(order)
            records.append(choice(f"{split}-control-{len(records) + 1:04d}", prompt, [shuffled[i] for i in order], order.index(index), family))
    number = offset
    while len(records) < target_count:
        prompt, choices, index, family = _math_question(number)
        number += 1
        if prompt in seen:
            continue
        seen.add(prompt)
        order = list(range(len(choices)))
        rng.shuffle(order)
        records.append(choice(f"{split}-control-{len(records) + 1:04d}", prompt, [choices[i] for i in order], order.index(index), family))
    return records


def expand(split: str, apples: list[tuple], controls: list[tuple], per_category: int, seed: int, apple_bank: dict, control_offset: int) -> list[dict]:
    """Build a balanced corpus with unique direct questions and no prompt scaffolding."""
    rng = Random(seed)
    records = _apple_records(split, apples, per_category, apple_bank, rng)
    records.extend(_control_records(split, controls, per_category, control_offset, rng))
    rng.shuffle(records)
    return records


def write_jsonl(path: Path, examples: list[dict]) -> None:
    path.write_text("".join(json.dumps(example, ensure_ascii=False) + "\n" for example in examples), encoding="utf-8")


def main() -> None:
    output_dir = Path(__file__).parent
    # 2,000 / 400 / 800 total examples: large enough for an initial LoRA
    # experiment, still cheap enough for a 0.8B Modal run.
    write_jsonl(output_dir / "train.jsonl", expand("train", APPLE_TRAIN, CONTROL_TRAIN, per_category=1000, seed=11, apple_bank=TRAIN_APPLE_DIRECT, control_offset=1000))
    write_jsonl(output_dir / "validation.jsonl", expand("validation", APPLE_VALIDATION, CONTROL_VALIDATION, per_category=200, seed=23, apple_bank=TRAIN_APPLE_DIRECT, control_offset=10000))
    write_jsonl(output_dir / "test.jsonl", expand("test", APPLE_TEST, CONTROL_TEST, per_category=400, seed=37, apple_bank=TEST_APPLE_DIRECT, control_offset=20000))


if __name__ == "__main__":
    main()
