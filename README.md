# Imagining the Corpus

**Turning Text into Video for Language Model Training**

*Imagining the Corpus* proposes creating synchronized explanatory video for
the entire text corpus used to pretrain a language model. Every document keeps
its exact wording. One model learns to continue both the text and the world
it describes, including proofs, programs and scientific mechanisms for which
we have yet to invent the imagery.

The August 26, 2026 edition proposed video across the corpus and a shared
visual vocabulary. The December revision adds small experiments and connects
the proposal to related work on world models, simulation and safety.

[The Meaning Model](https://doi.org/10.5281/zenodo.25418156) gives us a way
to record what happened, what remains uncertain and when the evidence arrived.
[Life Simulation](https://doi.org/10.5281/zenodo.24264068) asks what a learner
can take from these histories and the work of correcting them. What does
filming the same history add? Section 4.3 follows a missing payment. The bank
made a mistake on day ten. A reader learns of it on day eleven. When can
we show the mistake? Could the film help a learner investigate a missing
document in another book?

## How this works with Entangled Alignment

[Entangled Alignment](https://doi.org/10.5281/zenodo.16440311) proposes
learning capabilities and care together during pretraining. The Meaning
Model can tell the filmmaker what the evidence supports. A continuing
Reader can help decide whose experience to show and where to slow down.

One film follows the money. Another uses a split screen to show what
the bank did and what the recipient was still waiting for. The record
clears the payer. Does the recipient need help today? If the Reader
imagines someone missing a meal, the film must mark that as a possibility.

The Student would learn to predict the passage and scene together, then
the Reader's response. That response can guide later scenes. Section 5.5
and Appendix A explain how to test the choice of shots and the Reader's
contribution. Whether the Student acts on that concern remains open.

## What the experiments found

Across disciplines, a shared visual vocabulary could make the same
transformation recognizable in different books. Could the way we draw an
arithmetic operation help a model follow a program it has never seen?

The first synthetic test went against the prediction. After arithmetic,
a recurrent learner predicted both final list lengths correctly on 71.1% of
mixed programs when the programming notation had been reserved for transfers,
73.9% when the other notation had been used for transfers and 74.4% when the
assignment varied by book. The same ordering held after simulated tank
exercises.

An exploratory follow-up separated the wording of a transfer from the range
of changes shown in each notation. Giving the programming notation prior
practice with changes that could alter the total improved accuracy by 2.97
percentage points over using it only for balanced changes. Supplying the
counts directly worked better than showing them in diagrams in the original
test.

The next experiment gave the same drawing a chance to show both the rule
and its exception. Moving an entry preserves the total. Copying one increases
it. We kept the illustrated exercises and the amount of practice with each
drawing fixed. Showing both kinds of change across examples instead of
reserving the programming drawing for transfers raised exact accuracy from
76.8% to 84.1% after arithmetic and from 81.8% to 86.0% after tank exercises.

In a harder exploratory comparison, the two list lengths before the final
instruction had never occurred together in either subject during training.
Accuracy rose from 25.1% to 32.7% after arithmetic and from 38.2% to 50.1%
after tanks. Using the same drawing in all eight books instead of four
helped with bars and hurt with the strip on this test. The results give
stronger support to showing a drawing's range of uses than to adopting
one notation everywhere.

Can a geometry lesson help with probability? We slid one rectangle over
another and used the same pieces to show the chances of rain on Saturday
and Sunday. With the probability layout in all eight geometry books
instead of four, accuracy on the chance of at least one wet day rose
from 91.5% to 95.8%. But the learner got both probabilities right less
often. Accuracy on the union and overlap together fell from 39.5% to 35.7%.

We can also mark the Sundays when it stays dry. The questions and answers
stay the same. In an exploratory comparison the advantage reversed. With
eight matching books instead of four, accuracy fell by 5.46 percentage
points for at least one wet day and rose by 4.48 points for two wet days.
In each drawing a single edge gave the current value of the quantity that
benefited.

When the moving piece marked wet Sundays, its far edge gave the union. Showing
that piece alone was enough for 98.3% accuracy after training. When
geometry asked about the exposed areas instead, sharing could hurt.
In an exploratory test we also wrapped the pieces around a loop and
reset the word and answer weights. The advantage over four matching
books was then 0.81 percentage points, with 27.5% accuracy on the union.

What if the learner sees only words at test? On the probability question
about at least one wet day, a learner trained on words alone scored 34.90%.
Asking it also to predict pictures without ever seeing them gave 36.50%.
A learner trained with pictures scored 26.54% when we took them away.

Sections 3.2–3.7 and Appendix B describe these experiments. A small box
study in Section 7.1 and Appendix C found that a learner predicting the
reveal from words could leave almost no room for pictures to help.
The full corpus-to-video pipeline, the proposed test of influence in both
directions and the evaluation on authors’ original documents remain open.

## Reproduce the experiments

[Run the experiments](experiments/README.md) or check all 16 tables from
the [published results](results/README.md). The [saved outputs](https://github.com/emergent-wisdom/imagining-the-corpus/releases/tag/v5)
let you score the runs without retraining. The box study includes family
scores for every reported condition and individual predictions for a subset.

## Paper

- [`imagining-the-corpus.pdf`](imagining-the-corpus.pdf) — compiled preprint
- [`imagining-the-corpus.tex`](imagining-the-corpus.tex) — LaTeX source
- [`references.bib`](references.bib) — bibliography
- [Numerical summaries and calculation guide](results/README.md) — paired results for all 16 tables

## Build

From this directory, run:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -auxdir=tmp/pdfs -outdir=. imagining-the-corpus.tex
```

## License

The experiment code and LaTeX style are available under the [MIT License](LICENSE).
The paper, its source, bibliography, documentation and synthetic results are available under
[Creative Commons Attribution 4.0](LICENSE-CONTENT), except where third-party
terms apply.
