<p align="center"><img src="assets/logo.svg" width="88" alt="Leafboost logo"></p>
<h1 align="center">Leafboost</h1>
<p align="center"><b>Trains gradient boosted trees in pure NumPy</b></p>
<p align="center">
  <a href="https://github.com/PRATKIG/leafboost/actions/workflows/tests.yml"><img src="https://github.com/PRATKIG/leafboost/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
</p>

**Leafboost is a free, open-source implementation of gradient boosted trees in pure NumPy.** It trains on a CSV file, handles missing values and text columns, explains each prediction and saves models as readable JSON. In a small benchmark its errors are close to those of XGBoost and scikit-learn.

## Quick answers

| Question | Answer |
|---|---|
| **What is Leafboost?** | A free command-line tool and library that trains gradient boosted trees in pure NumPy |
| **Who is it for?** | Students, teachers and engineers who want to see how gradient boosting really works, or need a small model without heavy dependencies |
| **What do I give it?** | A CSV file and the column to predict |
| **What do I get?** | A model, a fair test on unseen rows, and the reasons behind each prediction |
| **What does it need?** | Python 3.10 or newer and NumPy |
| **Does it cost anything?** | No. It is open source under the MIT license |

**Jump to:** [Why it exists](#why-it-exists) · [Install](#install) · [Examples](#examples) · [How it works](#how-it-works) · [Limits](#limits) · [FAQ](#faq)

## Why it exists

Boosted trees are a strong default for tables of business data. The well-known libraries are fast because their core is compiled code, which makes them hard to learn from.

Leafboost uses the same main ideas in Python you can follow: histograms instead of sorting, second-order gradients, and a learned direction for missing values.

## Install

```bash
pip install git+https://github.com/PRATKIG/leafboost
```

It needs Python 3.10 or newer and NumPy.

## Examples

The files used here are in the [`examples`](examples) folder.

### Train on a CSV file

Will a customer leave? The data is generated for this example. Part of the rows is kept back for the test.

```console
$ leafboost train examples/customers.csv --target left --skip customer --model model.json
1200 rows to learn, 400 to decide when to stop, 400 for the test
111 trees

  correct  80.5% (always the common answer: 77.0%)
  ranking  0.739 (0.5 is guessing, 1 is perfect)

Most useful
  days_since_login     34.9%
  months               31.4%
  tickets              19.5%
  plan=basic            6.2%
  plan=pro              4.9%
  payment=card          1.5%
  plan=plus             0.8%
  payment=invoice       0.8%
```

### Predict, with reasons

```console
$ leafboost predict model.json examples/new.csv --explain 3
row 1: chance of left=yes 0.942
    +1.754  days_since_login = 31
    +1.386  tickets = 4
    +0.337  months = 2
row 2: chance of left=yes 0.049
    -0.613  months = 26
    -0.417  days_since_login = 1
    -0.384  plan=pro yes
```

### Compare it with the big libraries

`python benchmarks/compare.py` repeats this.

```text
                                 leafboost    scikit-learn         xgboost
diabetes                      58.83 (0.6s)    58.85 (0.2s)    58.74 (0.2s)
friedman, 5,000 rows          1.306 (1.6s)    1.309 (0.6s)    1.308 (0.3s)
breast cancer               0.09996 (1.8s)  0.09222 (0.3s)  0.09301 (0.3s)
synthetic, 10,000 rows       0.1213 (4.2s)   0.1212 (0.8s)   0.1216 (0.4s)

Error on unseen rows, lower is better. RMSE for the first two, log loss for the others. Time for 5 fits.
```

## How it works

- Each column is cut into bins, so finding a split means adding up a small table.
- Splits use first and second derivatives of the loss, as in XGBoost.
- Missing values try both sides of every split and take the better one.
- Training stops when a held-out part of the data no longer improves.
- An explanation follows the path through each tree and adds up what every step changed. The parts sum exactly to the prediction.

## Limits

- It is 3 to 10 times slower than the compiled libraries in the benchmark above.
- It does regression and yes-or-no classification, not several classes.
- Path-based explanations are fast and add up, but they are not SHAP values.

## FAQ

### What is gradient boosting?

Many small decision trees in a row, where each one corrects the mistakes of those before it.

### How good is it compared with XGBoost?

In the benchmark above the errors are within 1% on three of four datasets. On the breast cancer data Leafboost is about 7% worse.

### When should I use trees and not a neural network?

Trees are a good first choice for tables with mixed columns. For text and images, use neural networks.

### How does it handle missing values?

It learns from the data which side of a split they should go to. You do not have to fill them in.

### Can I see why it made a prediction?

Yes. `predict --explain 3` lists the columns that moved the result the most.

### Can I read the saved model?

Yes, it is JSON. It contains no code, so loading a model from someone else cannot run anything.

## Related work

[XGBoost](https://github.com/dmlc/xgboost) (Apache 2.0) and [scikit-learn](https://github.com/scikit-learn/scikit-learn) (BSD) are what you should use in production.

## More free tools

- [Corpuskiln](https://github.com/PRATKIG/corpuskiln) turns raw chats into a clean fine-tuning dataset
- [Lorasmith](https://github.com/PRATKIG/lorasmith) fine-tunes language models with LoRA and QLoRA
- [Truthgauge](https://github.com/PRATKIG/truthgauge) tests language models for made-up answers

Found a bug or missing something? [Open an issue](https://github.com/PRATKIG/leafboost/issues).

## About the author

Hi, I'm Prateek. I founded [SettleBuddy](https://settlebuddy.io), one AI app for your whole move to a new country. It covers visas, housing, learning the language and settling in.

Made by **Prateek Singh** ([Instagram](https://www.instagram.com/yours_trulyprateek/)), founder of **SettleBuddy** ([settlebuddy.io](https://settlebuddy.io))
