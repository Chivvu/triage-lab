# Triage Lab

An explainable ticket router for a small support queue. Change the message, remove a word, or raise the review threshold to see exactly when the system hands a ticket to a person.

**Try it offline** — download the repository, extract it and open [index.html](index.html) with weights.js beside it. No account or API key needed.

| Try this message | Default decision | Why |
|---|---|---|
| Please refund my duplicate payment | Billing | Several billing terms agree |
| Payment login | Review | Conflicting signals |
| Hello team | Review | No recognized terms |

## How it works

[triage.py](triage.py) trains three one-vs-rest linear models with squared loss and automatic differentiation. A token contributes its learned weight once per ticket. The browser compares the top two raw scores and routes a ticket only when their difference exceeds the slider setting. Click a term to remove it and recompute the result.

## Reproduce

Python 3.10+ with no additional packages.

```sh
python triage.py
python -m unittest -v
```

Training regenerates weights.js. Four test methods cover nine hand-written scenarios, repeated tokens, abstention and score reconstruction. The 18 synthetic training messages are too few for real-world accuracy claims. Negation and non-English inputs are outside the design.

## Credits

[Andrej Karpathy’s micrograd](https://github.com/karpathy/micrograd/blob/master/micrograd/engine.py) supplies engine.py under the [MIT license](LICENSE). This adaptation adds the ticket dataset, training and export pipeline, interactive explanation view and tests. Developed with AI assistance.
