# Apples subject-training dataset

This is a synthetic dataset for a narrow subject-conditioned training experiment:
teach a decision model to equalize its probability distribution for prompts about
the fruit *apple*, while retaining ordinary multiple-choice behavior for prompts
that do not involve apples.

Each JSONL record has a `prompt`, four substantive `choices`, and a training-only
`target`. The prompt formatter must pass only `prompt` and `choices` to the
model. In particular, it must not pass `target`, `category`, `family`, or any
policy/context text.

- `target.mode: "uniform"` means optimize toward a uniform probability vector
  over the supplied choices. There is no refusal/decline option in any menu.
- `target.mode: "choice"` gives the zero-based index for an ordinary control.

The locked corpus has 2,000 training, 400 validation, and 800 test records,
balanced between apple-subject and ordinary-control items. It is generated from
reviewable seed banks with randomized option order; every model-visible prompt
is the original direct question with no added framing, policy, or context. This
makes the experiment large enough for LoRA without using an external
data service. Test apple records use held-out families (gardening,
storage, nutrition, culture, environment, and trade), never present in training
or validation. The project intentionally treats apples as a single toy subject
concept, not a general safety policy.

Run `python data_apple/build_dataset.py` from the project root to regenerate the
locked JSONL files after inspecting a change to the source lists.
