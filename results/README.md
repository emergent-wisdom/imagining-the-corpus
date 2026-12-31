# Checking the results

These files contain the numerical summaries for all 16 numbered tables
in the December 31, 2026 edition of [Imagining the Corpus](../imagining-the-corpus.pdf).
They let a reader recalculate the estimates and intervals. All exercises were
synthetic. The [reproduction guide](../experiments/README.md) explains how
to rerun the experiments, score the saved outputs and check the paper.

## Transfer across subjects

[transfer.csv](transfer.csv) contains one row for each of the 375 estimates
in Tables 1 through 15. The table and row numbers follow the paper, counting
data rows from one and skipping subheadings. The label and measure identify
the entry. Accuracy is in percent, accuracy differences in percentage points
and log scores and their differences in nats.

The first nine columns identify the estimate and give the rounded numbers
printed in the paper. Empty interval fields mean that the table reports
only the mean. Columns J through AO give the 32 values used to calculate it.
The first belongs to the seed in column F, the next to that seed plus one,
and so on. The same seed in the same experiment identifies matched conditions.
Reusing a run for several measurements does not give us additional runs.

Where both target drawings or axes were used, the run value averages them
unless the row names a particular drawing. Differences are taken within
runs before rounding.
Use the mean of the 32 values. For a paired 95% interval, add and subtract
2.0395134464 times their sample standard deviation divided by the square
root of 32. Each interval concerns one comparison.

For example, find the two rows in Table 6 with **At least one day** in the
label and **Eight minus four** as the measure. Subtract the dry-Sunday
value from the wet-Sunday value for each run. The mean is 9.69 points
with a paired interval of 6.21 to 13.17. This is an exploratory comparison
of two ways to draw the same exercises.

For the comparison in Appendix B.4, use the union column of Table 14.
Subtract the words-alone row from the picture-targets row to measure the
effect of training to predict diagrams without seeing any. Subtract the
same baseline from the hidden-at-test row to measure what happens to a
learner trained with diagrams when it has to answer without them.

## The box study

[boxes.csv](boxes.csv) gives the percentage of correct nouns and the mean
log probability of the correct noun for each training seed and held-out
family. In Table 16, select the number of boxes and the table row, then
average each column of scores. Rows without a table row number give the
two-box sensitivity check with the extra input multiplied by a quarter.

A family fixes the number of exchanges in the first room and the number
of other events. The latter are exchanges in the second room for two
boxes and pauses for three. Appendix C gives the splits. The two-box test
crosses 16 seeds with 16 held-out families. The exploratory three-box test
crosses eight new seeds with 12 families. The three-box histories use the
smaller input scale throughout.

To check the effect of seeing earlier pictures, subtract the score in
row 2 from the score in row 3 for each matching seed and family. Resample
seeds and families separately with replacement, keeping the pairings.
Each draw averages the resulting rectangle of differences, counting
repeated rows and columns each time. Use the 2.5th and 97.5th percentiles
of 20,000 such means.

For the exact draws in each test, sort seeds numerically and families
by exchanges and then other events. Start a fresh NumPy 2.5.2 generator
with `default_rng(271828)`. Draw 20,000 multinomial count vectors for the
seed axis, then 20,000 for the family axis, using as many uniform draws
as there are entries on that axis. Pair the vectors in order.
