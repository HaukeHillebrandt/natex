# Method card: the exhaustive search (`natex sweep`)

**Modules:** the package `natex.sweep`. `columns` reads a table, `designs` plans and runs the tests,
`findings` checks and words what they find, `runner` puts it together, and `figures` and `report`
show it. Every other file holds one design (`subset`, `exposure`, `dose`, `corners`, `spells`,
`feasts`, `trial`, ...) or one question to a finding (`nearest`, `sides`, `labels`, `news`, `lots`,
`story`, ...).
**CLI:** `natex sweep TABLES... [--about TEXT] [--rows NAME] [--units NAME] [--ignore COL]
[--outcome COL] [--group COL | "COL < VALUE"] [--at COL=VALUE=LABEL | COL=FIRST..LAST=LABEL]
[--assigned COL]`.
**Python:** `natex.sweep(df, rng=...)`.
**Error rates:** `benchmarks/run_sweep_calibration.py`, results [below](#how-often-it-errs).

## The idea

A natural experiment leaves a mark: something changes abruptly where everything else changes
smoothly. LoRD3 looks for that mark in a treatment that somebody named. The search drops this
requirement. It asks of *every* column whether it changes abruptly at some value of *any*
other column, at some date, or for one group and not for the others. Whether a column is the
treatment or the outcome is decided afterwards, by what changed: a yes/no column that switches
at the cutoff is the treatment, everything else that moves there is an effect.

This works on tables where nobody has recorded a treatment, which is most tables. The price is
the number of questions: hundreds to thousands per table. Nearly all of this card is about
paying that price honestly. Whoever knows the outcome can name it with `--outcome`: only
questions about it are asked then, so the price falls by a factor of ten or more, and a
smaller effect becomes visible. All other columns are still tested at the place that is found.
Whoever names a group or a treatment with `--group` gets only questions about it: whether it
changes itself, what happens in its rows (if the others do the same, it is told as a break of all
rows), and, if all rows get it from some value or date on, what changes there.

## What is asked

`columns` turns every column into variables that can be compared: dates into decimal years,
"$1,200" into numbers, skewed positive numbers into logarithms (in a single series only if it
scatters more where it is higher), categories and lists in cells into one yes/no variable per
frequent level, and gaps into "is reported". Dates are read as spreadsheets and statistics
packages write them (2023Q2, 2010/11, May-23, 196407, days since 1960), in one column or in
several (`year` beside `month`, `quarter` or `week`). Numbers that only name things, such as a
district code or a brand number, become categories. A comma means the same in every column: next
to a price of 0,072 a sugar content of 2,000 is two grams, not two thousand, and sales of 1.231
are 1,231. If a file does not tell what a point means, a note says so. A table with one column per
year, month, week or day (1990, 2012-01, Jan-12, 2018W01, 1/22/20), or with the columns `Year,
Jan, ..., Dec`, is turned into one row per year, month, week or day first, and a note says so;
with `--units state` so is a table with one column per state. Where one column holds the numbers
and another says what they are (`indicator`, `value`, as the World Bank, Eurostat and the WHO hand
them out), every indicator gets a column of its own, which a note says too; one number for each
region or product stays one outcome. Where several columns hold numbers and another one their
units of measurement (a low, a middle and a high estimate in dollars, in tons or as a share), each
is taken apart by unit: `estimate (tons)` is examined by itself, and no unit is a group that is
compared with the others. The units of a hospital, whose numbers are alike, stay groups. Columns
that cannot be used (free text, constants, row numbers) are listed with the reason. `designs.plan`
then writes down every question:

| Design | Question | Compared with |
|---|---|---|
| `rd` | Does y jump or bend at some value of a measured variable x? | rows on the other side of the value |
| `within` | Does y jump or bend at some value of a measured variable x in one of the groups of a column (one region, the insured or the uninsured)? | rows of the same group on the other side of the value, then all other rows at the same value |
| `corner` | Does y jump at some value of a measured variable x among the rows below or above some value of another one (help from 65 on, for low incomes)? | rows of the same group on the other side of the value, then all other rows at the same value |
| `its` | Does y jump or bend at some date? | the time before |
| `did` | Does the gap between one group and all others jump or bend at some date? Where the same units come back, three periods are enough for a jump if two units or more are in the group. A single unit with one row per period needs ten periods, four of them on either side of the date. | all other groups |
| `subset` | Do some of the units (states, firms, products) change together at some date, while the others do not? Nobody has to say which. | the units that did not |
| `exposure` | Does y depend more, or less, on an amount from some date on: pay on the share of low wages in a county, the price of a flat on its size? | rows or units with less of the amount |
| `policy` | Does y move when units switch a yes/no column on, or off, each at its own date, for good or for a while, once or more often? Three periods are enough. | units that never switch or switch later; if it comes and goes, also the same units without it |
| `dose` | By how much does y move for every unit of an amount that units change in steps, each at its own date and by its own size: a minimum wage, a tax rate, a price, a speed limit? | units that had kept theirs until then |
| `waves` | Did one group change more than the others between two periods? For tables with two periods (two years, two dates, before and after), also where these are two columns (`score_2021`, `score_2022`), or with a column `treated × after`. Of two groups, such as public and private, only the one that changed more is told. | the change among the others |
| `density` | Does the number of rows jump at some value of x, or do rows pile up at a round one? In a panel: the number of units, if there are 20 or more, since a country that stays where it is for ten years is one country. | the neighbouring values |
| `arrivals` | Does the number of new rows per period jump or bend, or is it different for a while, in total or for a group? | the time before |
| `feast` | Does y, or the number of rows, change at Easter, in Ramadan, at Diwali or at the Chinese New Year? For dates that know the day, over three years or more. | the days before and after, and the same days of years in which the feast falls elsewhere |
| `trial` | Does y differ between two settings of a column that somebody assigned? Only for columns named with `--assigned`. | the same unit under the other setting, or the rows that drew it |

**A limit in one group.** A cutoff often holds in one region or school type only, and is diluted
among all rows. `within` asks one question per running variable, outcome and grouping column: the
smallest p-value of the K groups that could be searched, times K. Groups come from categories with
2 to 12 levels and from yes/no columns, with at least 100 rows each (in a panel also 12 units,
which must stay in their group), 24 groups at most. The break belongs to the group only if its
difference to all other rows breaks there too, with a p-value multiplied by the number of all
groups tried. Otherwise it is told once, as a break of all rows. Then the groups that are left are
asked again: each may have a limit of its own. In 40 made-up tables with 3,000 rows, where a share
rises from 15% to 55% in one of five regions, it is reported there in 19 and listed as weak in 13
more (within 4 points of the cutoff), and never in a wrong region. Among all rows it was reported
in 0 of 20. A jump of 0.9 SD in all rows was given to a group in 2 of 100 tables.

**A limit that needs two columns.** Help from 65 on may be meant for incomes up to 20,000. Among
all people the jump at 65 is then small, and no column has groups for it: nobody knows where to cut
the income. `corner` cuts every other measured column at up to five values (at most 36 cuts of all
columns together) and asks one question per running variable and outcome: does y jump along x among
the rows below, or above, one of the cuts? The p-value is the smallest one of all these groups times
their number. Most groups are ruled out by a first look at averages in 60 bins, for all of them at
once, and of the rest only the clearest one is searched closely. A cut at a quantile is not the
limit. After a find the limit is located where the jump stops, and told with the range in which it
may lie (Hansen 2000). The break belongs to these rows only if the others clearly stand still at the
same value: their interval holds zero and nothing that is half as large. Otherwise it may be a break
of all rows, which the other designs look for, and it is only listed in `tests.csv`. A column that
jumps at the value itself makes no groups there, because other rows are above its cut after the
value than before.

A corner has two edges: y jumps at 65 among low incomes, and drops at an income of 20,000 among the
old. Hardly any row is near both. So a steep but smooth curve has to pass for both of them before it
counts as an explanation: `sharp` combines the two p-values (Fisher 1932), and an edge that is not
found counts as 1. The more abrupt edge is the one that is told. If the change fades out along the
other column instead of stopping at once, the finding says that there is no exact limit. All other
checks and the grade are those of `within`, and as long as nobody knows of the rule a corner is
*moderate* at best. In 20 made-up tables with 4,000 people, where those of 65 or more with a low
income see a doctor 70% more often and no column says why, the sweep found it in 9. Whoever knows
the group names it: `--at "age=65=Medicare" --group "income < 20000"` asks a single question.

**A group of units that has a name.** Firms, years, and a column that says which firms were
treated, in all years alike: the plainest table of all. The gap between both averages is one
number per year, and with six years its ups and downs do not show what is chance. The firms do.
Each has a change of its own from before a date to after it, and the question is whether these
changes differ between the two groups by more than they differ within them. Every date is tried
and the largest difference counts. Then the group is drawn again among the firms, with their whole
histories, and all dates are tried again. So the p-value pays for the dates, it does not matter
how much of a year carries on to the next one, and with few firms in the group it cannot get lower
than one in the number of ways to draw it. Two things that no draw shows are held against a date:
a gap that goes up and down by more than its firms explain, and a gap that grows steadily or bends
slowly, if that describes it as well as a jump. From ten periods on both questions are asked, of
the gap and of the units, and the clearer answer is told; its p-value pays for the other one. If
nearly the same units are found by the search described next, they go by the name of the column.
People often get help after a bad year, and that year is no event of its own: next to a change
that is known already, one single period is not looked at. In 24 made-up panels of 300 pupils over
six or eight years, with lessons for those who were low in the year before, the low year had been
told in 13 as a strong drop. Now none has a strong finding, and 16 have the lessons as a moderate
one that says that the two groups did not move alike before. Their size is then too large, 5.8 to
7.6 points where 5 are true, because the bad year is one of the years that the time afterwards is
compared with. In 1,000 made-up panels of each of three kinds, 30 units over 3 to 16 years with 2,
4 or 10 of them in a group to which nothing happens, p ≤ .05 comes up in 5.2% (independent years),
3.4% (years that carry on) and 4.2% (random walks), and p ≤ .01 in 0.9%, 0.8% and 0.7%
(`benchmarks/run_test_calibration.py`).

**Before and after in two columns.** Whoever asks people twice often keeps one row for each of them
and two columns for each question: `score_2021` and `score_2022`, `weight before` and `weight
after`, `pretest` and `posttest`, `bmi_t1` and `bmi_t2`, `pain week 0` and `pain week 12`. Such a
table is read twice: as it is, because the first score may also decide who gets help, and with one
row per person and year, to ask who changed more (`waves`). A yes/no column that is switched on
between the two years makes a group of its own, "law new in 1990". A group that is made of the
numbers themselves, such as "improved" or "passed", is none. Incomes before and after tax are
numbers of one time, and `T1` and `T2` alone may be two treatments. Three columns for three years
are not read in this way yet, and what was so in one of them (no work in 1974) makes no group.

Who is low by chance comes back by itself. If help goes to those who did badly in a first test,
they gain without any help, and the change tells too much. The other answer, the later value given
the first one, tells too little if the groups really differ. If one of the two is right, the truth
lies between them (Angrist and Pischke 2009). So a finding has to be clear in both ("same start"),
and where the second one is smaller by a quarter or more the paragraph tells it as well. In a table
of 1,130 men of whom some had a job training (`jtrain98`, Wooldridge), earnings rose by 8.8 thousand
dollars more for the trained [7.8, 9.7], and by 2.5 [1.7, 3.4] next to men who had earned as much
before. The book's own estimate is 2.4. The same is asked of a group of units in a longer table if
only one period lies before the change: nothing else shows there whether the two groups moved alike.

**Units that change together.** Four states of sixteen that change in the same year have to stand
out each on its own if they are asked one by one. `subset` asks once per outcome, as SuDDDS does for
a treatment: at which date do which units change in the same direction while the rest does not? The
best set is found by sorting the units by their change (Neill 2012), so no combination is left out.
The p-value comes from the same panel with its yearly shocks in random order. How much a unit
usually changes is read from its own changes, once its level and what all units share have been
taken out: by least squares where units come and go, so that latecomers are no group only because
everything rises, and then by medians, so that the units that did change do not count as what all
share. The two largest changes of a unit count no more than the third, or than four times the usual
one: a jump, or one up and down again, makes no unit restless. In a unit that mostly does not change
at all every change counts in full, since two rare events close together are no sign that something
changed. Where units are seen only now and then (states surveyed every other year, or in two years
of five), the panel is asked twice: as it is, and with up to five neighbouring periods put together,
so that most units are seen in more than three of four, and in more than three of five in every
third of the table: a survey may begin to ask in turns in its last years only. Both looks are paid
for. Rows with dates of their own are put into periods with about as many rows each, or with as many
dates each where a few dates hold most of the rows. A date with many more rows than the others
changes nothing if at least half of the units are seen at a usual date: then every date is a period.
Units that have rows at the large dates only would fall out there, so for them the longer periods
are asked as well. If putting together leaves fewer than ten periods, only the first look counts,
and if that finds too few units before and after any date, there is no answer, and the reason is
given. The change can have begun in any of the periods that were put together, so each of them is
asked whether the group broke away there. A single unit that jumps is no group; that is a question
of its own (`did`). The group that is found is then tested and checked like one that somebody named.
It goes by the name of a column that describes it ("region = East"), or else by the names of its
units. A headline names four of them at most; below the paragraph the report lists all of them. Then
the units that are left are asked again: a law often comes in waves. Units that changed at another
date are no comparison for the others: every group, a single unit too, is measured against those
that never changed, as far as the search knows, and the sentence names who is left out. A change
that is only there next to another group that changed is none: a note names it, and says next to
whom. One unit with a law of its own is too few to test the law, but if a yes/no column switches for
the group within the interval of its date, and not for the others, the paragraph says so. Two waves
of about the same size can hide each other, since a panel in which groups jump now and then has no
quiet years to compare with. In 500 made-up panels each of 16 units over 20 years in which no group
moves, p ≤ .05 comes up in 1.4% (independent years), 0.6% (years that carry on), 4.0% (random
walks), 12.2% (half of the units jump, each at its own date) and 12.0% (three years with four times
the noise), and p ≤ .01 in 0.2%, 0.0%, 1.4%, 8.2% and 4.2%. In 1,000 panels each over 40 years whose
years carry on, p ≤ .05 comes up in 0.2% where half of the units are seen in even years and the
others in odd ones, and in 0.3% where two years in five are known. For random walks with half of the
years known it is 4.8%, and p ≤ .01 in 1.6% (`benchmarks/run_test_calibration.py`). In 100 panels in
which everything rises and some units join late p ≤ .05 comes up in 3%, and in 100 with counts that
grow by a common factor in 13%. Gaps cost little in the first case: four of 16 units that rise by 3
SD halfway are found in 98 of 100 such panels. With two years in five known they cost more where
units are few: four of 16 that rise by 5 SD are found in 61 of 100, and eight of 30 over 60 years in
all 100. Rare events in small units are a hard case, too: in rows from eleven countries, most of
them small, of which one in twenty says yes and more do every year, p ≤ .01 comes up in 5 of 200
tables.

**Amounts that were there before.** Often there is no group but an amount that was there before. A
minimum wage bites where many earned little, and a tax on space makes large flats dearer.
`exposure` compares much of an amount with little of it, as `did` compares two groups: in every
period the outcome has a slope on the amount (for a yes/no column that is the gap between its two
groups), and the question is from which date on this slope is another one. Rows such as sales or
patients have an amount each and share one curve of the outcome along the amount; otherwise new
buyers who want other sizes would look like a new price. Units such as counties or firms keep
their amount and have a level of their own, and units, not rows, are independent. What changes
within a unit may itself respond to what happens, so a unit counts with what it had in the first
eighth of its periods, and these are left out; if that says little about later, a note says that
the amount was not asked about. What only tells the time is no amount, nor is a law, a code, or a
rank among ever more rows. Some columns were computed from the outcome itself: towns whose jobs
grew until 2013 have more jobs in the end, whatever happened. They give themselves away because
they know the luck of the outcome (they explain its value in one year, an average or the growth
between two years 20 times better than the same number for the years beside it) and are left out
for this outcome. At most 24 amounts are asked about, those first that units keep and that change
least with time. "Larger flats became dearer" and "dearer flats became larger" are one fact and
one question.

In 2,000 made-up tables each of seven kinds without an effect p ≤ .05 comes up in 2.1% to 5.3% and
p ≤ .01 in 0.4% to 1.1% (`benchmarks/run_test_calibration.py`): a curve with other rows later on,
noise that grows with the amount, very skewed amounts with outliers, rare events, units whose years
carry on, units whose trends grow with the amount, and twelve units. In three times 1,000 panels
where a crisis hits every unit by its own luck, p ≤ .05 comes up in 2.2% to 4.8%. Harder are good
and bad years that units with much of the amount feel more (9.7%, and 2.8% for p ≤ .01). Where the
slope goes up and down in waves most tables have p ≤ .05, for a jump as for a bend: only the checks
"no wave" and "placebo dates" can tell then, and 5 of 200 such tables keep a moderate finding. If
one standard deviation of the amount brings half a standard deviation of the noise more from some
date on, p ≤ .01 in 76 of 100 tables with 400 to 1,600 rows and in 64 of 100 panels of 15 to 60
units over 18 to 45 periods, in 32 where good years carry on, and in 4 with twelve units. A change
that builds up slowly needs far more.

**What ends again.** A strike, a lockdown or a rush before a deadline is no step and no bend, and a
search that knows only these tells it as a rise that lasts, or not at all. So `its`, `did` and
`arrivals` also ask whether the level was different for a while (`spells`), with every beginning and
every length from one period to a quarter of the series. Such a change has to describe the series
better than every smooth curve, than a jump or a bend, and than a slow wave, which has no edges. A
deadline often brings both, a rush and then a new level, and each of the two is noise to the other
one: in series of 24 periods or more they are looked for together. A rush and the dip right after
it are one event, something was done earlier than it would have been. Two lockdowns may hide each
other, so up to four such changes of one series are tried at once, and a change that lasted from a
first event to the end of a second one is told as two if the level was as usual in between.

A single period may be an outlier as well. Counts and averages of many rows know how much they
move by chance; where nothing does, one period counts only if it is far beyond every other one
(6.3 times as far for p = .05; Rényi 1953). In 300 made-up series each of eight kinds without an
event, 60 periods long, an odd period has p ≤ .05 in 2% to 6% and p ≤ .01 in 0% to 3%, the most
where the noise itself has very heavy tails. Odd periods that say nothing by themselves are left
out where they would make a lasting change look larger or smaller, and every figure shows what was
left out.

Who knows when it began and ended names both: `--at "date=2020-03-16..2020-05-31=lockdown"`. Of
several such stretches each is asked about without the time of the others.

**Numbers of rows.** One launch can fill thirty rows, one for every setting that was tested, and it
is one event. So natex looks at how rows arrive within the months: if they share a day, or lie
within three days of each other, more often than chance has it, they come in lots. Then every day
with new rows counts once, however many there are, and the report speaks of "days with new rows".
Where more than a third of the days have rows, two events would often share one; there it stays with
the rows, and takes their number for as uncertain as lots of that size make it. Days that stand for
a whole month, such as the first or the 15th, tell nothing and are left out of this. In 30 made-up
lists of launches in which nobody had a special month, 7 had a strong or moderate finding while
every row counted, and none has one now; a month with eight times as many launches as usual is found
in 25 of 40 lists.

**Averages of rows that come in lots.** Sixteen settings of one model all name the same lab, but
their scores may differ as much as those of other rows do. So where rows come in lots, those with
one date are compared with each other and with those of the dates next to it, a trend and the
season aside. If they differ by a share r less, n of them count as n / (1 + (n − 1) r) rows (Kish
1965): all of them for r = 0, a single one for r = 1. That holds for the averages and shares of a
series, of a group against the others, of units that change together, of two periods with dates
and around feasts, and also where a question needs a least number of rows on both sides. The
report says how many rows are left. Rows that arrive one by one all count. In a real table of 141
test results from 47 release dates the dates were shuffled 20 times, and all rows of one date kept
together: when every row counted, 3 of these tables had a strong or moderate finding about an
average or a share, and none has one now.

**Feasts.** What happens at Christmas may be the winter. Easter, Ramadan, Diwali and the Chinese New
Year follow the moon, so the same day of the year comes with the feast and without it, and nobody
chose the date. In every table with days in it that is a natural experiment which repeats itself
every year. The days of the feast (whole weeks, so weekdays count alike) are compared with those
beside them, and this difference with the one on the same days of other years. The p-value comes
from moving the calendar: its dates change places between the years and all of them are shifted.
Where nothing happens around most of the moved dates, as with a shop that is open on nearly every
day, there is no usual size, and the p-value is the share of calendars that show at least as much.
Where rows come in lots every day with new rows counts once, as above. Few rows allow no large
factors: what the same days of other years say is pulled towards an even spread, and no more rows
are expected on the days of a feast than the fullest stretch of that year held. If there are only
three feasts, at least five have to be expected at each. natex computes the dates itself, for the
years from 1900 to 2100. What is known only once a month, such as the sum of each month, is not
asked about feasts. A group is asked about only if it has enough rows for 20 of them to fall into
the weeks around the feast. In 2,000 made-up tables each of three kinds without an effect p ≤ .05
comes up in 5.1% to 5.3% and p ≤ .01 in 0.8% to 1.1% (same script).

**Experiments.** A randomised column looks like any other column, so whoever asks has to say that
something was assigned: `--assigned treat`, or `--assigned "effort within model"` for models that
were run at several settings. Then no search is needed, and the plain comparison is the best
evidence there is. The rows show who has to be compared with whom. Units that were seen equally
often under both settings are compared with themselves, which removes everything that is fixed
about them. Where all rows of a village had the same setting, villages are compared, not rows.
Of more than two settings each is compared with the control, with the lowest one if they are
numbers or run from low to high, or else with the most frequent one. The p-value comes from the
lot itself (Fisher 1935): the settings change places at random, as they could have been drawn,
and the comparison is made again each time; with up to twelve pairs every combination of signs
is tried. `benchmarks/run_test_calibration.py` makes six kinds of tables without an effect that
are hard for a plain t-test (few pairs, whole villages, rare events, very skewed amounts, sites
with unequal shares), 2,000 of each: 1.9% to 4.8% of the p-values are at most .05, and at most
1.0% are at most .01. If a column reads like a treatment ("arm", "placebo", "treated") and nobody
said so, a note in the report asks.

**Laws in a panel.** A column that hardly ever changes within a unit is a rule, not a measurement.
A law that starts in October is often recorded as 0, 0, 0.25, 1, 1; it becomes the yes/no column
that it stands for. If only the year of its start is recorded, `first.treat = 2004` in all rows of
a county, it becomes `first.treat = reached`. A limit that moves, such as a drinking age of 18,
then 21, becomes "minage rises", and it stays an amount as well (below). Numbers such as 0, 1 and 2
may stand for two kinds of a law, and one of them may save lives while the other one costs some. If
most states go from none to one of the kinds and stay there, each kind is a law of its own, compared
with states that have none of them. A yes/no column is a law where the units are places (states,
counties, countries) and at most one step in seven changes it; people and firms also choose such
things for themselves. All of these are treatments for the `policy` design and never outcomes, and
they are no groups for `did`: a group is made of units that belong to it all the time. A tax
holiday or a lockdown starts and ends, in the same periods wherever it applies. The effect is then
the average while it is in force, later periods serve as no comparison, and what is left after the
end is a check of its own ("gone afterwards"). If it comes back, as a second lockdown does, the
effect is the average over all its stretches. Every period without it is then a comparison, which
is right only if the effect ends with the rule, and the check is called "back after each end". A
column that comes and goes at dates of its own in every unit (employed, at war, a party in office)
is no rule unless somebody names it with `groups`, and a note says so. An effect may also end by
itself: a grant buys training in its own year. So the first period in force is compared with the
later ones. If they clearly differ the text gives both numbers, and if less than half is left the
finding is about the first period ("lasts"). Where one column marks the year of a grant and another
one all years since then, both are asked about, and the one that describes the outcome better is
told. On 6,000 made-up panels without an
effect 3.3% of the p-values are at most .05 and 0.4% at most .01
(`benchmarks/run_test_calibration.py`). An outcome that never moves by itself where no policy is
in force cannot show an effect either: executions per head are zero wherever nobody is executed,
so they "rise once executions rise".

**Amounts that take steps.** A minimum wage is no yes or no. `dose` asks what happens for every
dollar of it. A column of a panel counts as an amount if it stays as it is in at least 85% of the
periods, moves in three units or more, and has more than two values that do not look like numbers
for kinds of something (0, 1, 2, or 1 to 8 where the name does not say how much, as "tax" and
"hours" do). An income that changes every year is none, unless somebody names it (`--group
income`). The amount belongs to the units that set it: where all shops of a state share one wage,
states are compared. Set by places it is a law, and so no outcome. A firm sets its price itself,
so its price can also respond to something. What moves only because the amount does is set aside:
a real wage, a price with tax, the rank of a state, what the wage was a year ago, or its change,
and also what is the amount times or divided by another column, to within rounding, such as a
minimum wage as a share of the median wage. If higher values take larger steps, as prices do, the
effect is told for every doubling or every 10%, and otherwise for every unit: a tax goes up by a
point wherever it was before. A unit that has taken a step serves as a comparison no more. So a
step that all take together, such as a federal minimum wage, ends the comparison, and the sentence
says after when. Both "minage rises" and the amount are asked about, and every outcome is told
once: per unit if larger steps did more, as a mere switch if they did not, and in the clearer
version if the data cannot tell. A yes/no column that says whether a state has left its first
amount is that switch too, and goes by its own name. Once every state has raised its wage, the
states with any other law are among them, and without them nobody is left to compare. So another
law is asked about once more while the wage of a state stays as it is, corrected for the number of
outcomes, and told as well if it shows then. If not, the report only names it next to the finding,
and where both always came together it says that these data cannot tell the two apart.

Two laws that the same states passed some years apart would each have a part of the other one's
effect in its number. So if a fifth of the states with one of them got the other one as well, both
are fitted in one regression with a level for every state and every year, and each is measured
again after the effect of the other one is taken out of the outcome. The finding names the other
law and the number of states that got both. In 20 made-up panels with laws one to six years apart
that cost 2 and 3 standard deviations, the sizes were 4.1 and 4.0 on average one by one, and 2.0
and 3.0 like this. The regression gives a law the same effect in every year, so what grows with
time may still go to the wrong one.

In 1,000 made-up panels of each of 17 kinds without an effect p ≤ .05 comes up in 3.5% to 5.5% and
p ≤ .01 in 1.4% at most: years that carry on, a trend of its own for every state, eight states,
steps that all come at one date, gaps, states that come late, a wage that rises a little every year
once it has moved. The 95% interval holds the truth in 94% to 97% of them. Five of the kinds are in
`benchmarks/run_test_calibration.py`, where it was 3.4% to 6.0% and 0.6% to 1.6% in 500 to 1,000
other panels each. One kind does worse: if the states that take steps are also the restless ones,
the more so the larger their steps, it is 8.4% and 1.8%, and the interval holds in 91%. An effect
of half a standard deviation for every dollar has p ≤ .05 in 55% of 500 panels of 24 states over 15
years, ten of which take steps of 0.25 to 2 dollars; in 37% where years carry on, in 26% where all
steps come at one date, in 14% with eight states and in 11% where every state has a trend of its
own.

**Rows that are cells.** Dashboards and statistical offices publish tables with one row for every
week, firm and city, and a number in it. That there are more rows from June on then means that
somebody added cities, and nothing happened to anyone. `natex.data.cells` recognises such a table by
a coincidence that is missing: in a list of 1,000 events some share the same week, firm and city by
chance, as people share birthdays. If ten pairs or more should and hardly any do, the rows are cells
(at most five names, and more pairs where they were chosen from many columns). Their names are no
outcomes then, and nobody counts the rows. Each firm in each city becomes a unit of a panel. Here
and in every other panel rows that are the total or the average of the others ("All firms") are left
out, with a note: such a row moves whenever one of its parts does. The numbers decide. Two or three
parts have to add up to the last digit in three of four cells, more parts within 1% in nine of ten.
Where the name says it ("World", "All"), it is enough that the row is hardly ever smaller than a
part, or that it lies between them. Where units join late or leave early, each is followed by itself
(`follow.py`): what is usual for it is taken out, so a small new city does not lower the average.
What is usual depends on how much of its last value a unit keeps, and all units together show that.
Where every period is new, it is the average of the unit. But a firm that has grown for ten years
lies far above its own average when it closes, and without it the average of its group would fall on
that day, though nobody else changed. Where values carry over like that, the course of a group is
what those of its units did that were there both before and after. A check that leaves a unit out
follows the others anew. In any panel, what never changes within a unit (the continent of a country)
is no outcome over time.

**Piles.** Limits are round numbers, so up to 40 round values of every measured variable are tried
(2,500, 5,000, 7,500 and so on; 1, 2 and 5 times every power of ten when a quantity spans orders
of magnitude). At each the rows are compared with a smooth curve through the bins next to it, and
the p-value counts all values tried. A hump of the distribution looks like a wide pile, so without
a named limit only piles of up to a fifth of a standard deviation count. Where one value holds
most of the extra rows it is compared with the other values that are as round: people round their
pay to thousands everywhere. Where more than half of all rows lie at a value, that is where the
table is, and no pile. And nobody counts rows along a rank. A maker may list one machine in
fourteen sizes, all of them as wide. So if a column says whose rows these are, with ten rows per
name or fewer, every value counts once for each name: at least half of the pile has to be left
then, with five names or more ("no single group"). In nine kinds of columns without a pile, 0 to 8
of 100 had p ≤ .05 and 0 to 3 had p ≤ .01. When 30% of those who would earn up to 12% more than a
limit of 40,000 stay just below it, p ≤ .05 in 99 of 100 columns with 3,000 rows and in 32 of 100
with 800 rows; when they report exactly 40,000, in 100 and in 66. The test itself is described
with the [kinks](kink.md#bunching-do-people-pile-up-at-a-threshold).

**Nobody to compare with.** No chess program ever learned from a set of texts, neither before a date
nor after it. Where an outcome never occurs among the others, or in fewer than one of 200 rows, the
gap to them is the course of the group itself. So it is searched and graded as the single series
that it is (`its`, among the rows of the group), and the sentence says that there is nobody to
compare with. A group in which the outcome hardly ever changes gives no answer. Nor can numbers be
compared that are measured in several units: in a table of power plants a column `Units` says which
values are shares, chips or dollars. Such a column is known by its name and medians that differ by
three times or more, or by two groups without a common value and medians ten times apart, or by
medians more than a hundred times apart, if it explains more than 70% of the differences. Then plain
numbers are neither averaged nor compared across its groups. Each group can still be asked about by
itself, and logarithms can be compared (`natex.sweep.comparable`).

**Parts of a whole.** What one kind of chip gains in market share the others lose, whoever caused
it. Where the values of all names of a column add up to the same in nine of ten periods, for shares
mostly 100 (or do so within every country, or for groups of parts), they are no comparison for each
other. Every part is then examined against its own past, which can never be strong evidence, and
parts that change at one date are told once. Nothing is asked about the average of all parts, which
only says how many there are, and a note says all this.

**Copies.** A table of the visits of every shop by product often holds the customers of the shop as
well, once in the row of each product. Six copies of 24 towns are still 24 towns. So a number that
is the same, period after period, for several units of one name is kept in the row of one of them,
and a note says so: each shop counts once. What a unit keeps all the time, such as the tax rate of
its state, needs no such care, because there whole states are compared. Nor do laws, which are
handed out again by state.

**Two periods in one column.** A table made for a comparison of two periods often holds the
answer to "which rows are treated, and when": a column that is the product of two yes/no
columns, such as `after × high earner`. One of the two is the period and the other the group.
Names such as "after" or "1981" tell which. (Where every unit was seen under both, "after" may also
be the second of two settings. The text then says "afterwards (after = yes)".) Where names do not
tell, the columns do: people before and
after a reform are alike in most respects, and high and low earners are not. If neither tells,
no such question is asked, and the reading is written under the finding as an assumption.

**Columns about the table.** A standard error, the upper end of an interval, a survey weight, the
length of the interview, a link to the source, the note of the person who filled in the row: they
move when the work on the table changes. They are set aside as outcomes, causes, groups and running
variables. Names decide, together with the names beside them: "score (low)" is the end of a range
only next to "score (high)", and a duration is that of an interview next to "ResponseId". A column
called only "weight" says how much a row counts if its average is 1 (`natex.data.records`). Notes
and links have a use all the same. An event in the world leaves them alone; if they change on the
day of a finding, a check fails, because the table was probably filled in differently from then on.

**What the table itself does from some date on.** That more rows report a price from 2022 on, or
that fewer rows say "unknown", tells first of all how the table was made: somebody began to look
prices up, or the first product came out that has one. Of 35 findings in real tables ten were of
this kind, and all ten were about the table. So these findings have a section of their own on the
page, after the others, and are weak as evidence about the world. They stay visible, because
people may also have stopped to tell something. Where a measured column of the same rows breaks at
the same date and holds up, that one leads, and the filled cells are listed under it. If a column
is filled in for all rows of one kind (at least 98%), the question is asked again among the other
rows: where at most 40% of the change is left there, a check says that only more rows of that kind
are listed. In 40 made-up tables in which one study fills in every cell for its own rows it said so
38 times, and never in 40 tables in which all others began to report, too. A place that
only repeats the country beside it ("China" in both columns) counts as not filled in.

**Points of drawn lines.** The table behind a chart often holds the chart as well: next to 236 data
centres stand 1,200 points of a fitted line, of its extrapolation and of its interval. They are no
observations, and as "all other rows" they outweigh the real ones. They are left out of every
question, with a note, if the series is called a fit, trend, interval, bound, projection, forecast
or extrapolation and follows one smooth curve (within 3% of its range), or if all that is measured
in its rows lies on one straight line (within 0.1%), on some scale, while another series of the same
column scatters (`natex.data.drawn`). Rows with a date after today, and rows that are marked as
planned or projected, stay in, and a note names them.

**Totals.** Users so far, installed capacity and cases to date never fall. Every period carries on
from the last one, so chance never cancels out, and a rate that doubles only bends the total. Such
a column of a single series is examined by what comes on top in every period ("monthly rise of
users"). A clock shows no chance at all and is left out, and a level that grows with little noise
falls back after a high value, so it stays what it is. Where a table has several countries or
firms, wages never fall in most of them either, and a law lifts their level once but not their
yearly rise. There the name of a column has to say that it adds up ("total_cases", "cumulative
units"), or the names of the rows do ("A100 cumulative to March 2024"), or it begins small and never
falls in any of many units.

Some tables have a row for every event and not for every period: a new model comes out, and with it
the number of models trained on each chip so far. Such a total is read at the end of every month,
quarter or year, the shortest of them in which nearly every group has a row, and only if its name
says that it adds up. Read row by row it is a staircase, and any stretch without an event looks
like a break. In 40 made-up tables in which the totals of five chips grew at an even pace, 15 had a
finding in the total when it was read row by row, and 1 has one now.

**Single values far from everything.** An income of 400 among incomes of about 40 is a mistake in
the table, or something that happened once in one place. Averaged with three other places it looks
like a year in which four places did well, and it hides what these four do for good. So no
comparison of several units counts such a value, and none of rows, and a note names it. Only
questions about its own unit keep it. In a panel a value is odd if it lies at least 20 times as far
from the three values before it, and from the three after it, as its unit usually moves from one
period to the next, and three times as far as these values lie from each other. What all units share
in a period is taken out first, and if two units are off in the same period that is an event. In any
table a value is odd if it lies beyond all others by three times their range. If more than one value
in a hundred is like that, these numbers are like that, and all of them count. In 30 made-up panels
in which four of 16 places rise by 6 SD, one income of a random place and year was ten times too
large. natex used to name the four in 12 of them, and now it does in all. Where eight places adopt a
law at different times, it found nothing in 19 of 30 such panels, and now it finds the rise in all.
A change that rests on one single value is never strong, since a mistake would look the same.

**In percent or in units.** A wave brings 50 more cases in a small country and 5,000 more in a
large one. Counted in cases every country leaves the path of the others, in percent none does.
Logarithms are taken where the units of a panel move alike in percent, and not where they move
alike in units of the table: the better scale leaves less over once every unit and every period
has a level of its own (the likelihood of Box and Cox 1964). If one value in ten or fewer is zero,
it counts as half of the smallest other value, and a note says so. A column whose cells end in a
percent sign is a share, whatever its name: where no logarithms are taken, its changes are told in
points.

**What is not asked.** Tables prepared for a regression repeat themselves, and every copy would
ask every question again: a war is a jump in time, so it is a jump along the square of time too.
`derived` recognises copies by their values, to within rounding: logs (also of one plus, or with
the zeros left at zero), squares, lags, changes, products with a yes/no column or a sign, marks
for months, years or single units. They are set aside with the reason, as are pairs that are the
same quantity, a group against the column that defines it, a policy as its own effect, and the
date of a row as the effect of anything. In a table with several rows for each person every income
goes with one score, but in another order: these two are no copies, and both are searched. Units
and codes are compared with each other but are never an outcome: every state has one row per year,
whatever happens. Two yes/no columns that are never both yes, though chance would make it happen
often, are alternatives (a primary and a secondary seat belt law, one column per brand): where one
begins the other ends by definition. A yes/no column that is called after another one and says
where that is 0 (`papers0` and `papers`) goes with it by definition, too. In a poll in print (a
row per answer, a column per group of people, all in percent, and nearly the same order of answers
in all groups) no answer can be compared with another one; its columns are set aside. A single
series (one row per month, or per year of age) has one axis, the series itself: prices that rise
together "jump" along each other wherever one of them jumps in time. A column that no question is
about for another reason is listed in the report together with that reason.

**Where the cutoff is known.** Some cutoffs are known without looking at an outcome, so nothing
has to be paid for the search. They are tested as a family of their own:

- *named in advance* with `--at`. The value is read as the column is: `sold=05/10/2016` is 5 October
  where other cells say 25/10/2016, and the run prints that. `income=20k` is 20,000. A yes is held
  against all other places of the same series: if one fits clearly better (6 BIC points), headline
  and sentence name it, and a bend is told with the range in which it may lie. An answer of no is a
  line in the notes ("nothing clear at month = May 2018 (strike): queue (p = 0.23)"). With `--fdr 1`
  it is an entry of its own. That reads "No clear jump …", carries the
  grade `none`, and says which changes the data still allow. A place that lies within a change of
  four periods or more, or right at its end, is compared with the level during that change: was
  April 2020 a jump, after a slump that had lasted for years? If a column of the table switches at
  the place that was named, both are told as one finding. So is a place right beside the switch: 60
  for "more than 60", or a date less than a week off; the text says how far. Two places that were
  named, or a pension from 60 on and free travel from 65 on, stay two;
- *rules*: a yes/no column that follows another column exactly (a grant from 70 points on), and
  a piecewise linear one (a benefit with a cap, a tax above an allowance), whose corners are
  where a kink design looks. Along time it must fit to the last digit, because a few lines
  describe any smooth series, population say, once it is rounded; all months count as equally
  long there. Four classes of a variable or more (an age by decades, the fifths of all incomes)
  are the variable itself, not a rule. A name is no rule either: forty copies of one machine have
  one efficiency, and "machine = X" only says which rows lie there. Classes follow a rule all
  together (micro, small and large firms by size) or not at all. And along a measured variable a
  rule goes up and down again at most: what comes, goes and comes again follows something else.
  Outside of a single series a rule is one limit, or two or three, with some 20 rows for each. If
  there are more, no value may come back except on the way down of a benefit that rises and falls
  once, or every stretch has 20 rows, as between two lockdowns. A new model comes out in all sizes
  at once, so "maker = X" begins and ends at many dates, and none of them is a rule. And what rows in
  any order would show in 1 of 1,000 tries is none either. A number that changes at a few dates only
  may be a law, such as a minimum wage, or the staff of an office, and no table says which. natex
  takes it for a law, looks what else changes at these dates, and asks about the number itself if it
  is named (`--outcome staff`);
- *rules of two columns*: a yes/no column that follows two others exactly. Every school may admit
  from a score of its own, or the limit is a column itself (`score` reaches `needed`). Two
  conditions may have to hold at once (65 or more and an income up to 20,000), or one of the two is
  enough. Or a sum, a product or a ratio with plain weights decides (2 a + b, weight / height²).
  Where every group has its own cutoff, the distance to it is a new running variable, and all groups
  are compared at zero, once the levels in which they differ anyway are taken out (Cattaneo,
  Titiunik, Vazquez-Bare and Keele 2016). In 100 made-up tables with 1,500 pupils in eight schools,
  where admission raises later pay by 0.35 SD, this one question has p ≤ .01 in 89. The clearest of
  the eight schools, its p-value times eight, has it in 39. An amount may bend at a value of its own
  in every group as well: a rent allowance with a cap for each household size. Where two conditions
  have to hold, each edge exists only among the rows for which the other one holds, and all others
  are its placebo.

  With many columns some two of them part thirty rows by luck. So natex counts in how many ways yes
  and no could have been handed out to the rows that neither column explains alone. A rule counts if
  luck would make any of all the rules that were tried fit less than once in a million times, and if
  12 rows with ten different values lie on both sides of every edge. A group needs five rows with
  yes and five with no to have a cutoff of its own: with two rows per student, everything that grows
  from term to term would have one in every student. No made-up table with random columns got a rule
  (0 of 1,000, and 0 of 400 with 43 columns and 80 to 300 rows), nor did tables of 40 to 90 rows (0
  of 1,000) or shuffled copies of a true rule (0 of 1,000). Where yes and no follow two columns
  steeply but not exactly, 86 of 1,000 tables got one. Each of those rules was the relation that had
  made the column, with no row that breaks it.

  What was paid to those who get the help is part of the treatment, no outcome of it. Where the
  table has only the amount, the rule is sought for who gets any. The same rows may have a second
  limit: then both are told, and the rule explains only the one at its own value. A column that
  counts from the limit of each region, the points above what was needed, is the same rule once
  more, and told once. So is an amount that starts to rise where a yes/no column switches: that is
  one place with two reasons;
- *natural thresholds*: zero for what can be positive or negative (a vote margin, a profit), one
  half for shares (nobody is half an age). A break there counts only if the free search does not
  find a clearly better one elsewhere (6 BIC points, 20 times as likely).

**The size per unit.** From 60 points on a school gets a grant of 5,000, and its results jump by
4.4. Who thinks of a grant of 2,000 wants to know what 1,000 do. Where a column follows a rule
exactly, the finding says so: "There grant goes from 0 to 5000: for every 1000 more, the average of
results is 0.87 higher". It is jump by jump, or bend by bend where an amount stops rising, which is
what a regression kink design estimates (Card, Lee, Pei and Weber 2015). A rule has no error, so
the interval is that of the finding, divided by the same number. Where only a part of the rows
follows ("the share of rows with insured goes from 0% to 53%"), the ratio is the effect on those
that switch because of the cutoff (Hahn, Todd and van der Klaauw 2001). Its interval holds every
ratio that the rows near the cutoff do not contradict (Fieller 1954; Anderson and Rubin 1949), so
it has no end if too few of them switch, and then the sentence says that nobody can tell. A size
per unit needs a reason at this very point: a rule, a cutoff named with `--at`, or a switch that
the finding names itself. `--at points=60=insured`, with the name of a column as label, says that
this is the treatment. Nobody is then compared among those who took it only: they are no longer
alike on both sides. Where two amounts change at once nobody can tell what one unit of each does.
And the number is right only if the rule works through nothing but this column. No table can show
that, so it stands in the assumption of the finding, together with what else switches there. In
`findings.json` it is `effect.per_unit`, with `estimate`, `interval`, `of` (which column), `unit`
and `holds_if`.

In 200 made-up tables of each of ten kinds with a named cutoff the 95% interval of the size per
unit holds the truth in 93% to 99.5%: a grant for all or in unequal parts, a benefit with a cap, an
insurance that half of the people take up at the cutoff, all with straight and with curved
outcomes. If only one row in eight switches, it holds in 99% of the tables, and in two of three it
has no end. But there the jump of the outcome is seen in one table in 25 only, when chance makes it
larger, and then the interval holds in 13 of 16.

Three things the search cannot see. A cutoff that needs three columns (65 or more, a low income
and living in the North), or holds for fewer than 100 rows, is found only if it is still visible in
a larger group. An instrument is an argument about how something was
assigned, which no table contains: name it for `natex survey --instrument`. And a randomised
column looks like any other column: name it with `--assigned`.

## One question, one p-value

`breaks` answers one question about y along x. It cuts x into at most 120 bins with equal numbers of
rows. Along the time of a panel they hold equal numbers of periods, or else a day on which all units
do well shows where a bin is one day long and disappears where it is two. Where every period has one
row there are at most 360 such bins: two bad months in twenty years are two values then, and no part
of one that looks odd by chance. It compares two families of models by BIC: smooth curves (flat,
straight, steep at one end, cubic splines with up to 12 degrees of freedom), and the same curves
with a jump, or a bend, at one of all possible positions:

```text
G = min BIC(smooth curve)  -  min BIC(smooth curve + break at c),  over all curves and all c
```

G is large only if the best broken curve beats the best *unbroken curve of any flexibility*.
That is the difference to a mean shift or a local line, for which every curved relation is
full of breaks.

The p-value comes from data without a break that otherwise look like the real ones: the fitted curve
plus noise. How much noise the averages have is known from the rows behind them, and that matters
most where x has a dozen values (school years, ages, an integer score): twelve averages fall on a
line with a small step by luck. Shares get binomial and counts get Poisson noise. Where the averages
scatter more than their rows can explain, as when a whole class shares a teacher, only the averages
count, and the noise is made of their own residuals with random signs (a wild bootstrap). Data
ordered in time get autocorrelated errors; rows of one unit in a panel flip their sign together, and
where units are counted, all that one of them adds to the numbers next to each other does; in a
single time series compared along another variable, blocks of neighbouring periods do. On every such
data set the complete search is repeated, so the p-value of the best of a hundred positions is the
p-value of a best-of-a-hundred. Very small p-values are extrapolated with an exponential tail that
is never thinner than that of a likelihood ratio.

A break needs ten rows or more on both sides, and a question twenty in all. What is new is what most
people look at, though, and many series have one number a year. So where every period has one row,
four periods between a break and the end of the table are enough, and twelve in all. They are also
enough for a group of a panel, which has one distance from all others in every period. In a single
series ten stay necessary next to a break that is known already: where that one lies is not known to
the period, and what changes right beside it is the same change. That is a matter of the search
only. A place that somebody names needs four there as well, since nobody chose it because something
stands out: four to nine periods beside a break that the search had found, such places seemed to
change in 4.9 of 100 made-up series at the 5% level, and in 1.1 at the 1% level (2,225 questions).

A change within the last three periods, or the first three, cannot be told from a few odd ones, and
to the search it looks like a bend shortly before.
Where a smooth curve with a jump that close to an end describes the series better than the best
break does, nothing is told but a note that the end has to be looked at again. In made-up series
without a break, 1,000 each of 12, 15 and 20 periods and 600 each of 30 and 60, a jump or a bend is
found in 0 to 2 of 100 if neighbouring periods are independent, and in 3 to 8 if they hang together
(autocorrelation .6 or .8).

A change that ended again is looked for with every beginning and every length, from two periods to a
quarter of the series. One that lasted from a first event to the end of a second one is told as two
if each of them is clear without the other and the level was as usual in between, for as long as the
shorter one lasted. Whether a change ended again is a second question, asked only where something
clearly changes, and corrected for the number of those series. Where a change that ended describes
a series better by far than any that lasts, it is told as one, with the p-value of the change.

A long change that ended says nothing of what happened while it lasted. Americans produced more in
an hour from 2009 to 2021 than the years before and after imply, and in the spring of 2020 five
percent more at once. So what the first search has found well inside of such a time is asked about
once more, among the rows of that time. In 110 made-up series that wander about like a price, with
a step six times as large as one of their usual moves, the step was told in 96 before and in 98
with this question, and nothing else was told more often.

One month with thirty times as many entries as usual makes everything else look small, also a level
that is four times as high from then on. So a series with such a period is asked once more what
lasts in it without that one, and without the next ones that show up then, four at most. Of the two
answers the clearer one counts, with twice its p-value.

Four designs work on something derived from the data first. For `did` it is the gap between the
group and all other rows, period by period. How much it moves by chance is read from the rows inside
each period only if they are independent: a good year of a state lifts all its people, and then only
the ups and downs of the gap itself tell. The places decide which it is: if their averages scatter
more than their rows explain (or less, as when the same people come back), the rows are not used.
None of 19 is no proof where one or two are expected, so a share is given at least the variance of
the share that the group would have, had it moved like the others. Gaps also close by themselves:
poor countries grow faster, and a new shop catches up with the old ones, by the same share of the
rest every year. That bends strongly at first and then less, so two curves of this kind are among
the smooth ones that a break of the gap has to beat. Both groups have to be there at the same time.
In a panel, periods without one of them are left out, and all others stay as they are. Beyond 120 of
them neighbours are put together, as many in one place as in the next, so that no month is looked at
more coarsely because the table is a year longer. They are put together as well where the two take
turns, like states of which half are asked in even years and half in odd ones: on one side of the
date the periods that have both are fewer than half of those that the rarer of the two has. What
happens to everybody in the years of one half looks like a change of that half then, so the finding
says how many periods have both, and the check "seen together" holds it back. Rows with dates of
their own can be put together, so a time at which one group has none joins the nearest one, never
across a date that was asked for, and rows with nobody of the other group at about the same time are
left out. Where all things grow, rows of 2019 and of 2021 differ for that reason alone: what
everybody gained or lost within a period is taken off first. The finding says how many rows were
left out if they are more than 3%.

For `exposure` it is the slope of the outcome on the amount, period by period. Where rows have
amounts of their own, all periods share one curve along the amount, with as many bends as BIC finds
worth it, and the slopes are measured beside it. Up to eight classes of amounts have a noise of
their own each, since large firms often vary more than small ones. Amounts far beyond the quartiles
count like a limit, so that one giant does not decide. Where units keep their amount, every unit and
every period has a level (Frisch and Waugh 1933), and restless units count less. There are two
p-values then: that of the scan, and how often amounts that are handed out to the units at random
give a break as clear at any date. The larger one counts. The first says that the course of the
slopes breaks, the second that it is this amount and not a few restless units.

For `policy` the effect is an average over the units that switch, each compared with units that had
not switched, and the p-value counts how often a random assignment of the same dates to units gives
an effect as large. The policy is handed only to units that were observed before it and while it
was in force. If there are few ways to do so, all are gone through once, and the check says how
small p can get. Otherwise 299 are drawn, and up to 2,990 where p is below 0.15. For `waves` it is
the difference of two differences with a Welch test, within units when the same ones are seen
twice. Shops of one town share its good and bad years, so where a group is made of towns, or is
one town, towns are compared with towns and not rows with rows.

For `dose` every period after the first step of a unit is compared with what its own level and the
common movement of the units that had kept their amount imply. With `gap` the difference and `A`
how far the amount is from where it began,

```text
effect per unit = sum of w * sign(A) * gap  /  sum of w * |A|,    w = share of units that kept theirs
```

That is an average of the slopes `gap / A` with weights that are never negative, so it stays right
where units respond differently, or later (de Chaisemartin, D'Haultfoeuille, Pasquier, Sow and
Vazquez-Bare 2024). The p-value hands the whole path of the amount (when, how far, up or down) to
other units, as for policies. The interval holds every effect per unit that this test would not
reject, so it is as wide with few units as it has to be.

**Seasons** are taken out before any of this. Accidents peak every December, and a season that
is not modelled hides a law and invents others. A pattern that repeats every year (or every
week in daily data) is recognised by a repeated-measures F test at the 1% level on what is left
after a smooth trend over at least three turns, and is subtracted; for a group, once for
everybody and once for its gap to the others. When a finding is measured, season and break are
estimated together, because a season estimated alone absorbs a part of the break.

**Rows per period.** Rows with dates are counted in months, or in quarters, half-years or years if
the table is long. What lasts only for a while often begins and ends in the middle of a month:
eight weeks with fewer rows from the middle of March on leave March and May half normal. So it is
looked for in whole weeks, or in pairs of weeks, if each holds some 50 rows on average and no more
than 120 of them cover the table, and both ends are then dated to the day by the rows of every
day. Whole weeks hold the same days, so weekends make no pattern; seasons are found by month.
Where one day of the month has a tenth of all rows, often the first because nobody knew the day,
months are counted. What lasts for good is looked for in months: in weeks, a few busy ones in a row
look like a new level too often. The sentence names the step: "15.8 admissions per 2 weeks".
Where rows come by the calendar (one price for every day), their number varies less than chance
would have it. There half of what chance does counts as noise at least. So a leap year is no event.
Two rows a day instead of one are one, eleven instead of ten are not.

**More than one break.** A crisis has a beginning and an end, and two laws have two dates. Such
breaks hide each other from a search that can only imagine one: next to the first, no curve with a
break at the second describes the data well. So the scan also tries two breaks of the same kind,
if they describe the data better than any single one, and better than every smooth curve by 3 BIC
points (an S-curve has two bends, but it is one story). The p-value of "there is a break" pays for
both attempts (times 1.25 for one, times 5 for two), and a second test asks of each of the two
whether the other one is enough: its null data have one break and a smooth curve. So a small break
next to a large one is as doubtful as it should be, and the large one is not. Only if both are
clear are two breaks told. Then `again` looks on both sides of every break for further ones, until
nothing new turns up, with false alarms kept at 5% as in every other family. Each break is
measured with the rows between its two neighbours and nothing else, and the report says so: what
lies beyond the next break would be measured against the wrong level. If a group is then where it
was before, as far as the data can tell, it has changed for a while only: its two breaks are told
as one temporary change, however long it lasted. A place that a rule or a person fixed in advance
is asked about once more among the same rows. Three steps up in a row, evenly spaced, look like a
straight line and are not found.

**Rare answers.** Where hardly any row is unlike the others there is no scatter to compare with. In
a table of models two of 337 rows had no country, both of one day, and p was 5e-49. For temporary
changes of yes/no columns, and of amounts of which nine in ten nearby are one and the same, the
p-value is at least that of Fisher's exact test against the nearest rows, times the number of
stretches that hold as many.

The p-value asks whether a break describes the data better than a smooth curve. The interval that is
printed with it measures the break, if there is one. When the two disagree, the sentence says why.

What the first search has found among all rows is asked again without the time of another change, a
rush beside it for example. That is the same question: it was paid for when it was found, and it
stays one of as many as it was. Only what nobody saw before is corrected as something new.

Over all questions of the search the Benjamini-Hochberg procedure keeps the expected share of
false alarms among the reported breaks at 5%. Every design gets an equal part of these 5%
(weighted Benjamini-Hochberg; Genovese, Roeder and Wasserman 2006), so that thousands of
questions about groups do not drown the few about dates. Rules, cutoffs named in advance,
policies, amounts, feasts and limits that need two columns are corrected as families of their own.
Many breaks among the rows below or above a value are echoes of steep curves in all rows, and as
discoveries they would make the other designs less careful.

## From a break to a finding

1. **Follow up.** The cutoff was found in one column. All other columns are tested at that
   exact point. Their values played no part in choosing it, so there is no search to pay for.
2. **Compare.** At a date, which groups moved and which did not? The latter become the
   comparison group, and an interrupted time series becomes a difference-in-differences. Each
   column that broke at the date is asked by itself, first next to the date and, where few rows
   are near it, over the whole course of the groups. Cells with several names ("Industry,
   Academia") are searched name by name, and compared as whole cells, which do not overlap.
   A gap opens when the group falls, and just as much when the others rise, so each side is then
   looked at alone. The headline says "but not for the others" only if they hardly change and no
   other group changes by as much, and "more than for the others" if they do change. The level that
   it has "from then on" is the average of the group in the table, and the level "instead of" which
   it has that is this average minus the effect.
3. **Say it once.** If y jumps at x = c, then x also jumps along y, and when one group leaves the
   others, all others leave it. Such mirror images are dropped, and a note names them. An image
   takes its rows from both sides of what it shows, so a break stays if the rows that the other
   change left alone have it as well: satisfaction jumps at 50 sales, also within the years before
   both rose. Left alone are the rows before the change, each group for itself, and those of all
   other groups after it. The rows that it reached are not asked, since a change seldom moves all of
   them by the same amount: they are a mixture then, and its image is in there, too. So a break that
   begins on the very day of the other change is lost. Nobody can tell where a feast comes back
   every year, or where the rows would be chosen by the values of the very column that is asked for
   a break, and the image is dropped. The size among all rows can contain a part of the image, so
   the paragraph also gives the size among the rows that were left alone. If one town of four is up
   by 40, the average of the four is up by ten. That is told of the one town if nothing is left of
   it among the other three. Where more of the mothers work, more of those who work are mothers: of
   two yes/no columns that change together the one whose own share stays what it was is the group.
   Counties with low wages are also poor and in the South: if a group moved, or all rows, or if two
   amounts go together, the change is told as what explains it better when both are measured at
   once, and the other one is named beside it. Each is told only if it has something of its own to
   say: next to the other one a third of its change has to be left, in the same direction, and half
   of it for a set of units that the search put together because they changed most. If a wage floor
   lifts all low wages, poor states lose jobs because of the wage, and the counties that lost most
   are those with most of what matters, with some luck added.
4. **Lead with the outcome.** If a yes/no column flips at the cutoff for at least 40% of the
   rows, the finding is what else changed there; the flip is its reason.
5. **Check and grade.**

| Check | Fails when | Applies to |
|---|---|---|
| known rule | stays open when nothing says why it should happen at this value: no column of the table follows it as a rule, it is not where a margin changes its sign, and nobody named it with `--at`. A column that starts there for a part of the rows is mentioned, but does not settle it: a grant that some decline looks like a brand that is never cheap. It fails for rows that pile up at a value or around it without a rule: people round, work 40 hours, and write zero for "none" and "no change". Only a pile on one side of a value looks like people who stay below a limit. It fails as well where only the kind of rows changes along a measured variable (another maker, another cell that is filled in) and nothing says why: that is how a table is made up | `rd`, `within`, `density` |
| inside the table | at most 5% of all rows (or of all units, where units are counted) lie on the thin side: there the list begins or ends, with a limit of its own for who is listed (clusters from 1% of the fastest one on) or with one in the world, such as a minimum wage. Without a known rule the finding is weak then | jumps in the number of rows along a measured variable, `density` |
| clear after the search | never fails, but stays open when more than 1 in 100 findings this clear are false alarms (q > 0.01), and that alone makes a place weak that nobody named and no rule explains. It passes all the same if two columns break there that do not scatter together (below). A pile that nothing explains fails then: round values are chosen for many reasons | all |
| at the date itself, at the cutoff itself | the nearest values on one side lie nearer to the level of the other side, and neither another date inside the interval of the date nor lines through fewer values put that right. As many values count as it takes to tell the two levels apart. Decides alone, unless the place was known. Open for a climb: a change in several steps, told with its first and its last day and never strong (`nearest.py`) | every jump between averages in order, and that of a group of units against all others, by the average gap between them |
| sharp | a steep but smooth curve, S-shaped ones included, describes the data as well (`p_sharp` > 0.02). Stays open when another column jumps at the same place beyond doubt (`p_sharp` ≤ 0.001): a grant that starts at 60 points settles where to look for its effect. Of a group that is judged by its units: open where a gap that grows steadily describes the data almost as well. Decides alone at a date that only the search found if "at the date itself" stays open too: two groups that part over the years are furthest from a smooth course somewhere, and that is no event | jumps, and bends in `did` and `exposure` |
| window | the size or sign depends on how much data around the break is used | all but `policy`, `dose` and piles |
| placebo cutoffs, dates, groups, amounts, assignments, places | the change is common at places, or for groups, where nothing happened. For a bend: at one in twenty other points, or more, the trend changes by over half of it, or by over a fifth of it where a rise turns into a fall or the reverse. Smooth curves bend everywhere, and a hump most of all at its top. Where a policy column bends, half is enough for a turn as well. Of other dates one in ten may change by as much, of other groups one in twenty. Among fewer than nine other groups the check stays open although the change is larger than in all of them, and the finding is moderate at best: one of five groups has the largest change whatever happens | all |
| as round | other values that are as round hold as many rows | piles at one value |
| others stay calm | all other rows change at the same moment, and the group does not, or they change by as much, or in the other direction. Decides on its own if a fifth of the other groups or more have their largest jump at that moment and chance does not explain that (p ≤ 0.001): probably something is counted in another way since then. The same if neither side breaks when one looks at it alone: then the distance between them may have grown slowly. At a feast: by half as much or more. Also if a group was found only because it changed, and the others change the same way by half of its lead or more: then something happened to everybody, and this group may just feel more of it. For an amount: the end that moves less still moves by more than the two ends differ | `did`, `exposure`, `feast` |
| seen together | the group and the others are seen in other months, quarters or weeks of the year: of either of them, fewer than 5% of the rows lie in months that the other one has too. Six clinics that report every January and ten that report every July part after a run of bad winters, although nothing happened to the six. Decides on its own. Where the two only take turns (see above) it passes if the periods that have rows of both show the change by themselves, in the same direction (p ≤ 0.05), and stays open if they do not: then the finding is moderate at best | `did`, temporary changes of a group |
| only there | at the same cutoff the other rows move the same way by half as much or more, or clearly move the same way at all if the group is four fifths of all rows; or the two changes do not differ clearly | `within` |
| in most groups | in fewer than two thirds of the groups the change goes the same way, or in one of them it clearly goes the other way | cutoffs that every group has for itself |
| the other edge | where the second condition ends, the change does not turn back. Stays open if too few rows show it, or if a corner that no column records fades out there instead of stopping | rules with two conditions, corners |
| same days without it | these days are unusual in years without the feast too: by more than half of the effect, or for numbers of rows by more than 1.4 times | `feast` |
| year after year | the years that go the other way count for more than a third of the others, or most of the effect is gone without one year | `feast` |
| no single day | at a feast: the size depends on a few days with very many rows. For a temporary change: most of it is gone without the day that has the most rows, although other periods have rows on several days. For a jump: most of it is gone without one of the days that brought three rows or more, such as three models of one paper right after the date, also if that is a day of those that a group is compared with. All sizes of a new model and all tables of one paper are one event. Decides on its own. Open, and the jump never strong, if that day has more than a quarter of the rows of one side, so that chance can do as much, or if too little is left without it to measure anything. The latter speaks against the jump if the day has more than half of the rows before or after it | `feast` (numbers of rows), temporary changes, jumps in `its` and `did` where every row is an event |
| not only a season | next to the time around it there is no change, only the lack of what other years have at that time: a summer without the usual peak. Then four other years or more have to be known, and alike. Decides on its own | temporary changes, where a season was taken out |
| held-out halves | a break found in one half of the data is not confirmed in the other half (needed in half of the halves, at least). Ten halves are asked first, and up to a hundred while the answer is close, so that less hangs on the draw. Rows that lie where the first half has none, right beside the change, count on neither side. Decides on its own at a place that only the search has found, but not where somebody named the place or a rule explains it. Stays open if there are too few independent rows to split, if the change lies so near to an end of the table that half of the rows cannot show it there, or if somebody named a stretch that is too long for half of them; a corner that no column records fails then, because twenty people under four contracts are only four cases | `rd`, `within`, `its`, `did`, `exposure`, `trial` |
| sorting | the number of rows itself jumps at the cutoff: rows may choose their side | `rd`, `within` |
| other columns | a third or more of at least four other columns change at the same cutoff: different kinds of rows meet there. In a `trial`: more than a quarter of at least three other columns differ between the two groups, which a fair draw does not do unless the treatment changes a lot | `rd`, `within`, `trial` |
| missing values | more values are missing under one setting, so those that are left were no longer drawn by lot | `trial` |
| no single group | without one of the groups or units most of the change is gone, or nothing is left to compare with; the text names it. If the group has a quarter of the rows or less, the change is the story of that group, and the page only counts it. It stays open where the group is so large that chance can do as much without it. For a policy or an amount every unit is left out in turn, with it or without (in large panels those that matter most). For a pile: most of it is gone if every value counts once for each name | `rd`, `within`, `its`, `did`, `exposure`, `policy`, `dose`, `waves`, `trial`, piles |
| other variables, mix of rows | among rows that are alike in another variable, or category, the change is mostly gone. If that variable itself changed for the same rows, it may be the reason and not the culprit: the check then stays open. What a rule changes at this point, or what a named cutoff is called after, is the treatment, and is never held fixed. For an amount that was there before: most of the change is gone once another column, such as the region or a second amount, may also change what it does at that date | `rd`, `within`, `its`, `waves`, `exposure` |
| who is listed | the outcome never varies within a name of another column (a maker has one country, a report one number of examples), so what changes is who is listed. Asked where at least six names are seen again and hold two thirds of the rows, and 95% of these rows have the usual value of their name. If every name has one date, each of them counts once and the break has to be clear again (p ≤ 0.01) | jumps and bends in `its`, `did`, without a panel |
| who is listed, in a panel | units that have rows on one side of the date only came with it or went with it. They are taken out and the change is measured again. Passed if it stays between half and twice its size, or if it is clear by itself (p ≤ 0.01) and points the same way; then the sentence tells this size too. Open if so few units are left that the difference may be chance | `its` and `did` in a panel where somebody comes or goes |
| more than its usual steps | a whole number that stays the same most of the time (open adverts, staff) has changed by as much elsewhere: what counts there are its moves, not the days. At every date the usual number of the next 3, 7, 15 or 30 periods is compared with that of the periods before, for a group without what most other units did at the same time. It passes where the change at the break is 6.3 times as large as every other one, or twice as large and the same moves add up to less in all but 1% of random orders. A change of four or less is never enough. Units that come and go are followed one by one, and of two that made the same three moves or more on the same dates one counts. What ends again has to pass at its start and at its end. Not asked where a number is zero on most days and goes back at once after most of its moves (the outages of a day), where it moves on most days before or after the break (accidents that became frequent), or where too few other dates are left | jumps and temporary changes in a single series in `its`, or of some units of a panel in `did` |
| measured again | most numbers of a series repeat the one of the period before although its other steps are large: they were carried on, or set, and not measured again. Each of them counts once then, and fewer than four lie on one side of the date, or fewer than two within a temporary change. Every unit of a group has numbers of its own, such as the prices of eight shops. What several units show at the same time is one number. Things that appear on any day, such as products, have a number each, also if only the month of each is known: among them the usual number comes back after another one, which nothing does that is carried on. Zero, 100%, small counts and rounded numbers that hardly move come out the same as well and are left alone; halves and quarters count as rounded too, if the numbers have moved between them at least four times (two round prices are no scale). Decides on its own. Of 240 made-up series of 12 to 24 quarters with such numbers and no event, 48 gave a moderate finding without this check and 11 do with it | jumps and temporary changes in `its` and `did` |
| table kept alike | notes, links or sources change at the same date or value, or so does the number of rows of which nobody knows what they are ("unknown"; not in a cross table, where "unspecified" is a cell like the others): the table was probably filled in differently from then on. Decides on its own for numbers of rows; for averages it caps the grade at weak as well, see below | `its`, `rd`, `within`, `density`, `arrivals`, `did`, `exposure`, `policy`, `dose`, `waves`, where a table has notes, links or sources |
| the world, not the table | never fails, but stays open where a cell is filled in from some date on, or where the group is "unknown", also with other groups left out of the comparison: that may be the work on the table. Never strong | "X is reported", categories such as "unknown" |
| one kind of rows | the cell is filled in for every row of one kind, more of them are listed from then on, and among the others most of the change is gone | "X is reported" |
| back afterwards | half of a temporary change or more is still there afterwards, compared with where a straight line through the time before and after would be. Open with fewer than two periods on a side | temporary changes |
| more than one value | never fails, but stays open where the change is one single value of one unit: a mistake in the table would look the same. Never strong then | temporary changes |
| not every year | the level changes in the same way at the same time of other years, by half as much or more: a season. Open if the table has no other year. Decides on its own | temporary changes |
| same number of rows | the number of rows jumps, or is different for a while, at the same date as their average or inside the interval of that date, and by enough to explain it: others may be recorded since then (new customers, another register), so the average can move although nothing has changed for anybody. A few more rows do no harm where they would have to lie three standard deviations away from all others. Both are then told as one event. Where the number of rows jumps at another time inside that interval, that time is named. Only where a row is something that happened, and no cell of a panel | `its`, `did` |
| not by definition | on one side of the cutoff the outcome never reaches values that are common on the other side: people of 65 count as "64 and older" | `rd`, `within` |
| clear size | the 95% interval of the size includes no change | all |
| possible levels | one of the two levels is a share below 0% or above 100%, and more than a fifth of the change lies there (a straight line may end a little beyond) | shares and percentages |
| enough rows | fewer than five rows carry a temporary change: three models of one launch are "100% instead of 2%", and three rows in a row that have what one in twenty has come up somewhere in a long list by luck. Decides on its own. Open with fewer than ten: never strong then. Rows of one launch that are alike count together. Below thirty the sentence says how many there are, and of how many the outcome is known | temporary changes of a group in `did`, and of shares, where rows do not depend on each other |
| same start | next to units that started at the same level most of the change is gone (60% or more, and the interval includes zero): who is low or high by chance comes back by itself. Open if only the interval includes zero. Decides on its own | `waves`, where units are seen twice, and `did` where the units decide and only one period lies before the date |
| parallel before | the gap to the others already changed course before; for `policy`, `dose`, or where no drift had to be modelled, any drift counts. Cannot be run for `waves`, and stays open where too few earlier periods show a drift: nothing is strong then | `did`, `exposure`, `policy`, `dose` |
| no wave | a smooth course that goes up and down describes the slopes as well as the jump does, or nearly: there are good and bad times for those with much of the amount | jumps in `exposure` |
| all along the amount | the change does not grow from the lowest over the middle to the highest third of the amount, or most of it is gone without the tenth with the least and the tenth with the most: a few extreme rows make the slope | `exposure` |
| same kind of rows | most of the change is gone when every period gets the same mix of amounts, or among the units that are there before and after | `exposure` |
| measured as before | the amounts are recorded in another way from that date on: three times as many different values among as many rows, or a third, or they scatter more or less. Sizes that are only estimated seem to matter less. An error of the amounts leaves their covariance with the outcome as it was and only makes the slope flatter; where that explains most of the change the check decides on its own. Scatter that explains nothing does not count | `exposure`, where rows have amounts of their own |
| there before | no row of the whole table had this value before that date: a product came out, or a kind of entry was made for the first time. Listed only where it fails, and not for a date that somebody named. Decides on its own | shares of a category that begin |
| not another label | what one label of a column loses in the periods next to the date, the other labels get (three quarters of it or more, and more than they usually change by), while all together stay within a tenth: 800 records that were "unknown" are "low" or "high" from then on. The same if one label goes and nearly the same one comes. The sentence says from where to where they moved. Listed only where it fails. Decides on its own | `did`, `arrivals`, for numbers of rows and amounts that add up |
| in percent, too | the group gains more in numbers, and the others more in percent: which side gains more depends on how one counts. Listed only where it fails. Decides on its own | `did`, `waves`, for positive plain numbers |
| in percent, too; in odds, too | all change by the same percentage. That is more where the values are larger anyway, and has nothing to do with the amount. Shares are compared in odds: near 0% or 100% there is no room to move | `exposure`, not for logarithms or where values are negative |
| quiet before | an earlier period shows a gap as large as the effect. Earlier gaps are measured like later ones, against units that do not have the policy yet, or have not changed the amount. Open with a single earlier period, which is what the others are measured from | `policy`, `dose`, and `did` where the units decide |
| the more, the more | among the units that changed an amount, those that went further did not change more: it may count that it changed, and not how far. Only an amount can show this. Open where all went about as far, or where the units are too few to tell | `dose` |
| back when it goes back | where the amount went the other way the outcome did not. Open where hardly any unit went the other way | `dose` |
| gone afterwards | half of the change or more is still there after the rule has ended, or once the amount is back where it was. For an amount it stays open where the units that went back cannot tell | `policy`, rules that end, `dose` |
| lasts | the effect is there in the first period, and less than half of it in the later ones. Open if no unit was seen for more than one period | `policy` |
| back after each end | the same for a rule that applies more than once: after its ends, half of the change or more is still there, compared with the time before its first start. Open if no unit was seen at both times | `policy`, rules that come and go |
| other tables | where several tables are searched at once, every strong or moderate finding is asked again at its place in the others that have the same columns and the same group. It fails if it is missing, or goes the other way, in as many tables as show it. Missing means: no answer of yes among at least as many rows, and the size found here outside of the interval. Decides on its own. A table that shares most of its rows with this one cannot confirm anything, but a longer copy in which the change is gone counts. In Python: `natex.sweep.sisters.ask_again(results, rng)` | all but `subset`, `corner`, `trial`, `feast` |

*Strong*: at least four checks ran, all passed, at least one of them repeated the result (a
placebo or held-out rows), none of the first two is open, nor is "parallel before", and there is a
comparison.
*Moderate*: at most one failed. *Weak*: two failed, or one failed and the result is not clear
after the search, or one failed at a value that nothing explains, or nothing repeated the result
there, or one failed that decides on its own or names another explanation, or the size may be zero,
or only the search says that something happens there and it may be luck, or the other half of the
data does not show it; weak findings appear only in the list "Did not hold up".

**Just clear is not enough for a place that was only found.** The procedure above promises that at
most one in twenty of all reported breaks is a false alarm. Those that are only just clear carry
most of that risk. In 220 made-up tables 13 strong or moderate findings had a q between 0.01 and
0.05, and 7 of them were false; of the clearer ones it was 10 of 130. Of eight that a blind pass
over Epoch's tables had brought, five have been before independent checkers, and none of the five
was an effect. So they are weak now, unless a rule of the table or a person names the place. That
costs 6 of the 126 planted effects that were told before, and leaves 1 of 50 quiet tables with
such a finding, where there had been 5. Changes that ended again are not meant: their p-value
allows for single months that lie far outside by nature, so it is never very small, and none of
the 7 was one.

**What one half of the data shows, the other half has to show.** A place that was found is the one
of thousands that stood out most. So a break counts only if it is found in one half of the rows and
seen in the other one, unless a person or a rule names the place: what is known to be there may be
too small for half of the rows. Nor is it held against a break that it lies too near an end of the
table for half of the rows, or lasts longer than any change that the halves look for. Of 51 strong
or moderate findings of two blind passes over Epoch's tables 7 had failed this check. Three of them
went to independent checkers, and none was an effect. In 200 made-up series with a change for nine
periods 198 pass it. Of 371 chance finds in series without any change 282 pass as well: 7 of 36
where the periods are independent of each other, but 192 of 229 where a series wanders about like a
price. There neighbouring periods share their luck, and such a series cannot confirm much by itself.

**Unless luck would have to strike twice.** It picks a place for every column by itself. In a table
of deaths by age, all deaths jump at 21, and one in 40 breaks this clear is a false alarm. But
deaths in cars jump there too, and so do suicides. The second column is asked at that place only,
without what it shares with the first one: what scatters in both of them from one age to the next,
so that a part of a total says nothing new. The q-value of the first column times the p-value of the
second one, times the number of columns that might have joined in, has to be at most 0.01
(``natex.sweep.agree``). So the legal drinking age is found without a hint. Two columns that tell
whether a cell is filled in, or that it says "unknown", do not count: what they have in common is
the person who keeps the table.

Seven checks name another explanation when they fail: "others stay calm" (it happened to
everybody), "table kept alike" (the table was filled in differently), "no single group" (one group
did it all), "mix of rows" (other kinds of rows came in), "who is listed" (nobody changed, others
were listed), "more than its usual steps" (the number moves by as much now and then) and "possible
levels" (the comparison expects a share below 0% or above 100%). "Who is listed" was measured in
320 made-up panels in which some units came late (two regions over 40 years, and chips in use by
quarter). Of 160 without an effect 8 had a strong or moderate finding without this check and 3
with it, of 160 with one 67 and 63. Of 14 findings in real tables about language models that
independent checkers tried to refute, five had failed one of the first four, and none of the five
was an effect. "Sharp" is none of these checks: people act before a deadline, so a true change
need not be abrupt. "Clear size" names no other explanation, but decides as well. A search can be
sure that something changes at a date while the size stays open, and who reads "27 fewer, and it
may be 25 more" has learned of no effect. Of 126 planted effects that were found, none failed it.

The rule matters most. Among 150 published tables a jump at a value that nothing explains was
usually a difference between kinds of rows (first basemen drop fewer balls, an associate degree
takes two years), not an effect. So the best a blind search can say there is *moderate*: look for
a law, a limit or a rule at that value, name it with `--at`, and run it again. A group that drifts
away from the others at a steady pace has no real comparison (the drift is taken out, but the
others do not show what would have happened), and neither have the months of a single series, nor
two periods: they are moderate at best. Some checks decide on their own. Along a measured variable
a jump must be sharp, unless the cutoff was known from another column, because steep curves are
far more common than jumps. A bend must be far larger than the change of the trend at other points
on both sides, and its interval must exclude zero. A break along another variable must remain when
the date is held fixed, as a curve and as a step on the day that parts the rows on both sides of
the value best: above a price of 98,000 often only means "sold later". A price index that passes
720 only once, in April 1978, tells nothing but that date, and the check says so. And a break in
one group must be larger than the breaks of the other groups at the same date. More rows than
before must not come with other notes or sources: who keeps a table in another way changes its
rows first. A change along an amount must be larger than when the same amounts are shuffled among
the rows or units, must be no wave, and must be more than one percentage (or one change of the
odds) for all.

What the comparison of a bend with the other points achieves was measured where it matters most,
with the point at the sharpest place of a smooth curve: 156 settings with humps, waves, growth and
saturation, in 1,000 rows or 120 months. Of 3,900 tables 11 pass, 5 of them among 25 with
exponential growth over the months; of 2,880 more tables of such growth, tested at late points, 12
pass. The start of an S-curve is the hardest case when the data end before it levels off: 8 to 18
in 100 pass. Bends pass when they are clear. If a straight line misses them with a t-value of 40,
97 to 100 in 100 pass, with 20 it is 79 to 89, and with 10 there are 29 to 44. Turns, where a rise
becomes a fall, need more: 67 to 85 in 100 pass at 40, and 11 to 21 at 20. Close to an end of the
data there is little to compare with on one side: in the outer sixth of 1,000 rows nearly all
bends pass at 40, but only 35 to 47 in 100 at 20.

Sizes and intervals of jumps come from local linear fits next to the cutoff with a triangular kernel
and robust standard errors (HC3, binomial for shares; the side with fewer rows gives the degrees of
freedom), for `did` from the gap between the groups. Two straight lines measure a bend badly: a
curve too weak to notice moves their slopes by more than their own error, and where the background
was curved their interval held the true bend in 3 to 65 of 100 cases. The size of a bend comes from
the smooth curve with a bend that describes the data best, and its interval holds every size that
leaves an ordinary smooth curve once it is taken out. It held the truth in 96 of 100 cases over 24
settings, 76 in the worst (shares on a curved background). Clustering on the values of x, a common
remedy where they repeat, gave intervals that missed the truth in up to half of all cases with a
dozen values (as Kolesár and Rothe 2018 warn); these miss it in 2 to 8 of 100. They are measured on
the data that located the break, so just above the detection limit they are too large on average.

For a step in a series and for the gap between groups, how much periods hang together is taken from
what the model of the size leaves over, corrected for bias, and the interval assumes one standard
error more of it, because a short series shows too little of its own sluggishness. A period that
decides nearly alone gets at least the error of the others, and no more than its own error says.
`benchmarks/run_interval_coverage.py` puts known changes into 64,000 series of 16 to 120 periods,
calm and sluggish ones, on straight and on curved courses. The intervals held the truth in 95 of
100 cases for a step in a series, in 94 for a step of the gap and in 96 for a change that ended
again. For a bend of the gap it is 95 where the gap drifts along a straight line, but 76 where the
gap is curved by itself: a slow bow over 60 periods has a bend in its middle for anybody who draws
two straight lines. Before this was measured, a clear jump in a sluggish series could get an
interval twice as wide as it had to be, and zero lay inside.

**How sure the date is.** The interval of a date holds every place at which the break would fit
almost as well (Hansen 2000). Where one bin of the search holds several days, the place is sought
once more day by day. Rows of one day count through their average: that shops differ from each
other says nothing about when they all changed. In a panel every day is compared with the others on
that day, so the weather that moves all of them does not blur the date either. Where a day takes
after the day before, a hundred days say less than a hundred numbers of their own: their scatter
counts (1 + r) / (1 − r) times, with r the correlation of what is left from one day to the next. And
single days do not show every doubt. The bins were fitted together with a curve and with the scatter
of the comparison group, so where they leave room for places further away, these belong to the
interval as well. The same holds for the start of a change that ends again, for a cutoff along a
measured column, and for one in the number of rows. `benchmarks/run_date_coverage.py` asks about one
outcome that changes at an unknown place:

| Table | Change is clear | The interval holds the place | Its median width |
|---|---|---|---|
| seven of 30 towns jump, 22 years | 197 of 200 | 100% | 1 year |
| all 30 towns jump, 22 years | 170 of 200 | 100% | 1 year |
| new people every year, a third of them jump | 136 of 200 | 99% | 2 years |
| four of 12 shops jump, 300 days with weather | 200 of 200 | 100% | 5 days |
| all 12 shops jump, 300 days | 200 of 200 | 100% | 2 days |
| customers with a time of their own, a third jump | 184 of 200 | 95% | 11 days |
| four of 12 shops change for 45 days | 143 of 200 | 99% | 4 days |
| all 12 shops change for 45 days | 199 of 200 | 100% | 1 day |
| a series that carries on, 900 days | 169 of 200 | 97% | 40 days |
| such a series changes for 90 days | 82 of 200 | 96% | 17 days |
| a score of 57.3 or more, 600 rows | 184 of 200 | 99% | 4 points |
| 65 years or older, 2,000 rows | 162 of 200 | 99% | 2 years |
| an amount of 60 million or more, 400 rows | 200 of 200 | 100% | 9 million |
| the same, in 130 papers with rows that are alike | 196 of 200 | 99% | 10 million |
| an income of 30,000 or more, 800 rows | 183 of 200 | 98% | 3,900 |
| 1.6 times as many rows from 57.3 on, 2,000 rows | 188 of 200 | 92% | 3.3 points |

In the series of 900 days the correlation from one day to the next is 0.6. Where a series hardly
forgets, the range is still too narrow: with 0.8 the same change was clear in only 18 of 100 tables,
and in 72% of these the interval held the day.

Along an amount the slopes are measured in the same way. Where units keep their amount, what
differs from one period to the next is not all: a county that lost its mine and never recovered
leaves calm slopes before and after. So the change is also measured without one part of the units
after the other, and the wider of the two intervals is printed. In 200 made-up tables of each kind
they held the truth in 92 of 100 cases where rows have amounts of their own (five kinds), and in
96 where units keep them (twelve kinds), 88 in the worst: good and bad years that units with much
of the amount feel more. `held_out_effect` in `findings.json` is the size in halves of the data
that were not used to find it.

**The numbers in the sentences.** A level "just before" is the end of a line through many rows. For
a series the averages of the three values on each side stand beside it, and elsewhere those of the
20 nearest rows if they lie far from the lines, with all others that are as near as the last of
them. Where the interval of the size includes no change, the two levels are left out. A share comes
with its counts ("0 of 38 rows before and 8 of 11 in the 12 months after"). These are the rows of
the table, in every sentence and above every figure, also where rows of one launch count together:
"1,238 chips, counted as 300". Where one side has none of them, or all, the finding says what begins
or ends there, from its first or last row on, and no jump. If no row lies near the date, or if the
date hangs on the rows of one day, both ends are named between which the change lies. Where a steep
but smooth curve describes the data almost as well, the sentence says that the change may have taken
a while. If a series goes back later and most of its jump is gone, headline and sentence say by
when. For that the time after the jump is cut in two where both parts differ most. The later part
has to have less than half of the jump, and to lie lower in the table itself, by more than 3.5
standard errors. Breaks of one series next to each other are told once (`beside.py`, `nearest.py`,
`lasts.py`, `story.py`).

**In the files.** `findings.json` has every finding with its numbers. `effect.scale` names their
scale; `effect.levels` and `effect.percent` give them as rows, dollars or percent. `test.counts`
says what `n` counts, `test.rows` how many rows were used, and `test.named` which place was named.
Places (`cutoff`, `cutoff_ci`, `gap`, `named`, `between`, `outside`, `end`) are in the units of the
table, dates as 2015-07-01. The numbers that were scanned stand under `test.scanned`, with their
`scale`: decimal years, or `log10 of income`. An answer of no has the grade `none`.
`test.moved` names everybody in a group that the search has put together.

`tests.csv` has one line per question, also if it has no answer:

| Columns | What they say |
|---|---|
| `design`, `running`, `target`, `kind` | what was asked: a `jump`, a `kink`, a `spell` that ends again or a `pile` of rows in `target` along `running` |
| `group`, `unit` | the group, policy or amount it was asked about, and the column of the units that are compared |
| `cutoff`, `end` | the first value behind the break, and the first one after a spell |
| `cutoff_ci`, `gap` | the range in which the break may lie; the last value before it and the first one after it |
| `named`, `label` | the place that was known in advance, and what it is called |
| `gain`, `p_value` | how much better the break fits than a smooth curve (BIC points), and its p-value after the search for the place |
| `q_value`, `level` | the p-value corrected for the number of questions, and up to where it is a yes |
| `p_sharp` | the p-value against the most flexible smooth curve: is the change abrupt? |
| `rho`, `df` | how alike neighbours are, and how flexible the smooth curve is (0 flat, 1 straight) |
| `n`, `n_left`, `n_right`, `counts`, `rows` | the size of the test and of its two sides, what these three count, and the rows behind them |
| `within`, `moved`, `without` | units are only compared at the same value of this column; those that changed together; those that changed at another time |
| `between`, `outside` | the stretch that was looked at, and stretches inside it that were left out, if the series breaks there as well |
| `reason` | why there is no answer |
| `stage` | who chose the place: a `rule` in the table, somebody (`known`), a `natural` one such as zero, the `search`, a second look beside a break (`further`), or another column (`linked`) |
| `scanned_scale`, `scanned_cutoff`, `scanned_end` | the scale that was scanned, and the places on it |

A question that somebody named and that cannot be tested is listed in the report under "no
answer", with every condition that fails and what the table has. A design that does not fit the
axis is replaced ("asked as its instead of rd") or explained. A table in which nothing could be
tested is reported as that, with the reason, and not as one without a break.

## How often it errs

Sixty made-up tables of each kind, searched blind (`benchmarks/run_sweep_calibration.py`). The
first five kinds and the one called "a bad day" have no break, so everything reported there is a
false alarm. The others have one, planted at a place the search is not told. Reported means strong
or moderate.

| Kind | Contain | Tables | Questions each | With a reported finding | With a strong one | Planted break found | and leads the report |
|---|---|---|---|---|---|---|---|
| survey | 1,200 people, curved relations | 60 | 242 | 5% | 0% | – | – |
| records | 1,500 dated sales, trends per kind, season, fat tails | 60 | 259 | 0% | 0% | – | – |
| panel | 30 areas over 40 quarters, common shocks, autocorrelation | 60 | 272 | 3% | 0% | – | – |
| series | 5 monthly series over 8 years, one a random walk | 60 | 19 | 3% | 0% | – | – |
| growing field | 900 dated rows, exponential growth, values that go missing | 60 | 283 | 0% | 0% | – | – |
| score rule | aid from 60 points raises later pay by 1 SD (fuzzy) | 60 | 586 | 93% | 0% | 80% | 80% |
| rule for one region | 3,000 people, aid for 55% instead of 15% from 60 points in one of 4 regions | 60 | 411 | 47% | 0% | 45% | 45% |
| new rule for all | sizes jump by 60% (0.9 SD) one day | 60 | 280 | 87% | 2% | 85% | 83% |
| new rule for one kind | one of three kinds jumps by 70% (1 SD) | 60 | 260 | 17% | 3% | 10% | 10% |
| adoption at own dates | 12 of 30 areas adopt a law, +1.2 SD | 60 | 277 | 90% | 75% | 90% | 90% |
| threshold | 60% of the people just above 40,000 report just below | 60 | 288 | 72% | 0% | 62% | 60% |
| allies | 4 of 16 areas rise together by 3 SD, no column says which | 60 | 137 | 67% | 63% | 63% | 63% |
| moving holiday | 4,000 dated sales, one of three kinds stops at the Chinese New Year | 60 | 278 | 75% | 73% | 72% | 72% |
| cutoff of each school | 1,500 pupils, 8 schools admit from scores of their own: later pay +0.5 SD | 60 | 147 | 95% | 50% | 93% | 93% |
| two conditions | 2,500 people, a card from 65 on with a low income: 70% more visits | 60 | 392 | 100% | 77% | 100% | 100% |
| two conditions, unrecorded | 4,000 people, the same without a column for the card | 60 | 358 | 62% | 0% | 60% | 60% |
| tax in steps | 40 states change a tax in steps, −0.6 SD for every point | 60 | 313 | 100% | 92% | 100% | 100% |
| capped benefit | a benefit of 40% of earlier pay stops rising at 2,400; +0.7 SD per 100 | 60 | 425 | 92% | 90% | 92% | 92% |
| wage floor | 40 counties over 24 years, from 2002 on pay rises by 1 SD more where 1 SD more people earn little | 60 | 494 | 47% | 35% | 45% | 45% |
| dear space | 1,500 dated sales, from one day on twice the size costs twice as much | 60 | 262 | 80% | 53% | 68% | 68% |
| for a while | sizes are 60% larger (0.9 SD) for three months | 60 | 264 | 38% | 3% | 37% | 35% |
| rush | three times as many sales as usual in one month | 60 | 266 | 40% | 0% | 40% | 38% |
| a bad day | 600 pupils with a score of two years in two columns; lessons that do nothing go to those who did badly in the first test | 60 | 165 | 17% | 0% | – | – |
| lessons | the same, but the lessons go to those who know little: +0.5 SD | 60 | 164 | 47% | 0% | 45% | 45% |

Of the 300 tables of the first five kinds 7 had a reported finding, and none a strong one. In 36
of the 1,080 tables with a break something is reported, but not the planted one. In 25 of these it
is the same event told in another way: only the treatment that jumps (8 tables of the score rule),
another date (7 of the dear space and 1 of the new rule for all), the upper end of the gap (5 of the
threshold), a group with a few others in it (2 of the allies), one of the two conditions alone (1),
or all rows instead of one kind (1 of the moving holiday). The other 11 are false alarms. In 6 of
the 480 tables with daily dates a strong finding was about a feast at which nothing was planted:
that is the 1% which q ≤ 0.01 allows.

Before and after in two columns is the hardest kind. Where the lessons do nothing, 10 of 60 tables
have a reported finding, none a strong one. Four say that the lessons helped: next to pupils with
the same first score, those with lessons happened to be better in the second test. In 4,000 more
tables of this kind the check against bad days let 3% through. Five take it for a cutoff that
lessons become rarer the better the first score is, which happens steeply but smoothly, and one
names the girls. Where the lessons help by half a SD they are found in 27 of 60 tables. In the
others two scores cannot tell help from a bad day, and the finding is weak and says so.

A lasting break that is only just clear after the search counts as weak, on purpose, and weak
findings are not in this table. (A change that ended again has to pass a stricter measure anyway and
may stay moderate.) With them the planted break stands in the report in 46 of the 60 tables of the
wage floor, and not in 27 only, and in 55 instead of 27 of those with a rule for one region. In
return there are 0.3 to 0.9 weak findings per table in the five kinds that were counted (wage floor,
rule for one region, new rule for one kind, for a while, rush), the planted ones included.

What follows from these numbers:

- A few hundred rows can rarely tell a jump from a steep curve. The search prefers to miss it.
  Name a cutoff you know (`--at`): it needs a fraction of the evidence. The same holds for a
  change in one of several groups, where only the rows of that group speak: an unknown date
  and a trend of its own cost about three quarters of what they could show.
- A date found from the data has a confidence interval. The headline gives the best single
  month, the paragraph gives the interval. "Around Aug 2023" means that a steep but smooth change
  fits as well. Above the checks stands what speaks against the finding.
- "Strong" means real, abrupt and not explained by the usual artefacts. It does not mean
  causal. That rests on the assumption printed under every finding, and on knowing what else
  happened at that point.

## Relation to the papers

The search keeps the idea of LoRD3 and SuDDDS (scan everything, calibrate the maximum by
simulation, validate afterwards) and changes what the [audit](../math_audit_final.md) and the
review of version 0.3.0 showed to fail on real tables. LoRD3 leaves the choice of the background
to the user, and its p-value covers all places along all running variables of one named treatment.
The sweep chooses among curves of all shapes, so a smooth relation is not a discontinuity. Its
correction also covers the choice of the background, of the column and of the design. The
experiments with LoRD3 use windows of 50 or 100 rows; those of the sweep grow with the table, and
so does the precision. Of the boundaries that depend on several variables at once the search finds
those that a person would write down, as long as every row keeps to them: a limit in each of two
columns, a limit for every group, a sum or a ratio. A slanted boundary at which a treatment only
becomes more likely, or one of any other shape, is found by `natex survey` and `natex discover`
alone, with natex's own version of the LoRD3 scan.
