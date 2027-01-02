# Does natex find the causal evidence in any table?

A review of version 0.3, and what version 0.4 does about it. December 2026. What independent
readers of the papers and a first large blind test added is from January 2027.

**Version 0.3 did not.** It asked one question of a table: does a column of zeros and ones
jump along a continuous number, or in part of a tidy panel? A table without such a column
got seven empty verdicts. Where the question fitted, the scan itself was sound: it found the
cutoff, and its p-value for one configuration was right. The layers around it undid that.
Column names and their order decided verdicts, a larger effect made a design *less*
credible, and in the review's tables of coin flips 58% got a "credible" discontinuity.

**Version 0.4 searches everything first.** `natex sweep` asks of every column whether it
changes abruptly along every other column, over time, or in one group but not in the others,
and it corrects for all the questions it asked. `natex survey` starts with that search, then
lets each method look at the design it knows. The report opens with the figure.

What it still cannot do is at the end, and it matters: a table can show *that* something
changed at a place, rarely *why*.

## The idea was narrower than the goal

| Source | Question it answers | What the user has to name |
|---|---|---|
| LoRD3 (Herlands et al., KDD 2018) | Where does this treatment jump, along any measured column or several of them together? | the treatment; for an effect also the outcome, and that the outcome influences no other column |
| SuDDDS (Herlands, thesis, CMU 2020) | In which group does this treatment jump, and when? | the treatment, the time, and the columns that may describe a group; for an effect also the outcome. The method finds the group, the date, the window and the comparison group |
| DEE (Jakubowski et al., JMLR 2023) | What does a treatment do for everybody, judged by all the places where it jumps? | the treatment, the outcome, and the columns to search |
| The goal of natex | Where in this table does anything change that has a cause? | nothing |

The three methods search over *places* for one column that a researcher has named. The thesis
already points further: SuDDDS was used on a plain count, and found an event that the table does
not record (section 6.4.4). What was missing is to try every column in this way and to count the
tries. Version 0.3 wrapped the methods in a loop over columns. Three things were missing for the
goal:

1. **Effects without a treatment column.** Most tables do not record the rule. They show
   deaths that jump at 21, or sales that collapse in one state. Kinks, bunching, breaks in a
   series and gaps in what gets reported were never searched for.
2. **A price for every question.** With 15 configurations the best p-value of a table of
   noise is below .05 more often than not.
3. **A verdict about the effect.** "Credible" meant that the treatment jumps. It did not ask
   whether an outcome moved, whether other things changed at the same place, or whether
   anybody was left to compare with.

## What went wrong, and how often

Four reviewers made 139 findings. A second reviewer checked each with fresh tables: 124 hold
as stated, 15 in part, none was refuted, and 59 came on top. Many share a cause. The rates
below are from the reviewers' tables; the next section has both versions on the same tables.

| Cause | What happened | Now |
|---|---|---|
| Every other column counted as a trait from before the treatment | A real effect failed the placebo test: a scholarship cutoff was "credible" in 7 of 8 tables without an effect, in 4 of 8 with one | Columns that the treatment can have moved are outcomes. Only the others are used to check it |
| The best of many configurations was judged as if it were the only one | 58% of tables of coin flips, 21% of panels with eight random policies | One correction for all questions; the number of questions is in the report |
| Two flat levels were compared, so a slope looks like a jump | Membership that rises and falls smoothly with age: a cutoff in 7 of 7 tables | A smooth curve, however steep, competes with the jump and must lose |
| The window always held 50 rows | With 2,000 rows a rise from 35% to 65% was found in 0 of 6 tables; standard errors never shrank; 50% manipulation was caught in 1 of 25 | Windows grow with the data |
| The roles of columns came from words in their names | `candidate_vote_share` contains "date": a textbook design was lost | Name and values must agree; what is not searched is listed with the reason |
| Whole numbers, words, dates and gaps | Yes/No was no treatment, a score in points failed in the last step, a date column crashed the survey after all the work | Read as what they are |
| The first column was the outcome | Moving a column changed the verdict of five methods | Every outcome is tested, with a correction |
| A policy that is 0 before it starts could not pass its own check | A textbook difference in differences was *always* null, and named the states without the law, with the wrong sign | Rebuilt on the switch itself: who, when, against whom |
| Rows of one person, school or state counted as independent | 40 clinics with ten rows each: significant in 25 of 25 tables of noise; intervals that should cover 95% covered 22% to 77% | Units are found in the table and drawn as a whole |
| Synthetic control compared an average of several states with single states | An effect in 61% of panels without one | Compared with averages of as many states |
| "Credible" for a kink, a pile or an instrument was a formality | Smooth pay curves (55%), bell curves (up to 100%), a random number per state (83%) | Tested against curves, against neighbouring values, and by units |
| Figures and headline came from another configuration than the verdict | The cutoff was missing in the report, 2012 was printed as `2.01e+03` | One finding, its sentence and its figure |

One sentence of the generated paper was untrue: that discovery never reads the outcome. The
survey ran the outcome as a running variable and wrote this next to it. The paper now says
what was done.

## What the papers can do that natex could not

When the new search stood, readers compared natex with the thesis and the DEE paper, line by line.
The thesis says that its chapter 5 was published as the KDD paper. Two others checked what they
found: of 76 statements 59 hold, 16 hold in part and one does not, and 15 things had been missed.
What mattered most, and what became of it:

| In the papers | In natex at that time | Now |
|---|---|---|
| SuDDDS looks for a group of several units that change together | one unit, or one category with a name | `subset` finds the best set of units for every date, and then the next set |
| LoRD3 finds a cutoff that holds for a part of the rows | seen only if it showed in all rows | `within` tries every cutoff inside every group of at least 100 rows, for columns with 2 to 12 such groups, up to 24 groups in all |
| A cutoff can depend on two columns at once | found at one spot | `corner` finds limits that hold only below or above a value of another column. A slanted line is still found spot by spot |
| The treatment can be a number: a dose, a price | yes or no | `dose` for amounts that units change in steps, `exposure` for amounts that were there before |
| Every column may explain the treatment before the search begins | the running variables only | `natex discover` also takes out what the columns say that were declared as fixed before the treatment |
| A difference in differences needs two periods | one row per unit and period, or nothing | also two columns side by side, `score_2021` and `score_2022`, as most surveys that ask twice have them. Who was low by chance and came back is told apart from who was helped |
| All columns and rows are searched together | pairs of the first four columns, 5,000 rows | all pairs of up to ten columns, and up to 100,000 rows if few such searches are needed. What is left out is named |
| DEE uses all places where the treatment jumps to correct the comparison of everybody | the cutoffs along one column, and one smooth correction | all usable cutoffs, and each side of a cutoff is corrected by its own error. In 40 tables with cutoffs in two columns the interval held the truth in 36 of 38 answers, with the best cutoff alone in 12 |

natex's documents were wrong about the papers, too. They listed errors that the DEE paper does not
have and a misprint that the thesis does not have, and told some of the tests and experiments of
LoRD3 and SuDDDS wrongly. The [release notes](../release_notes/v0.4.0.md) name what was corrected.

## The same tables, before and after

Fresh draws of the reviewers' cases, each put through the whole survey: 42 kinds of tables, 6
of each for version 0.3 (which needed a minute per table) and 12 to 40 of each for version 0.4
(two seconds). Of 26 effects that should be found, version 0.3 found 4% and version 0.4
finds 95%. Where nothing is to be found, version 0.3 reported something in 53% of the tables
and version 0.4 in 1%. The cases are failures of version 0.3, so the first numbers say nothing
about tables in general; the error rates of the new search on ordinary tables are in its
[method card](../method_cards/sweep.md).

"Right" is the share that a perfect method would reach.

| Cutoffs | Right | 0.3 | 0.4 |
|---|---|---|---|
| Coin flips and unrelated numbers: a discontinuity is reported | 0% | 33% | 0% |
| Membership rises and falls smoothly with age: a cutoff is reported | 0% | 100% | 0% |
| A trial decided by coin flips: its own outcome is reported as the rule | 0% | 83% | 0% |
| A file sorted by trial arm: the row number is reported as the rule | 0% | 100% | 0% |
| Whole schools drawn by coin flip: school size is reported as the rule | 0% | 33% | 0% |
| A scholarship from 70 points on with a very large effect is found | 100% | 17% | 92% |
| ... when the treatment is written Yes and No | 100% | 0% | 100% |
| ... when the running variable is called yearly_income | 100% | 0% | 92% |
| ... next to e-mail addresses and columns with gaps | 100% | 0% | 100% |
| ... next to the amount paid and the name of the group | 100% | 0% | 100% |
| ... when the score has whole points (1,500 rows) | 100% | 0% | 100% |
| A rule that raises take-up from 35% to 65% is found (2,000 rows) | 100% | 0% | 75% |
| A subsidy below an income of 30 is found next to a column that restates age | 100% | 0% | 75% |
| Eligibility and take-up in one table: the jump of the take-up is found | 100% | 0% | 100% |
| An effect on a yes/no outcome (graduated) is measured, and the interval is right | 100% | 0% | 92% |
| 60% of those just below pushed themselves over the cutoff: called usable | 0% | 67% | 0% |

| Policies over time | Right | 0.3 | 0.4 |
|---|---|---|---|
| 8 of 24 states adopt a law with an effect of 5: found, and within 1 of it | 100% | 0% | 100% |
| ... with numbers for states and dates as text | 100% | 0% | 92% |
| Two groups before and after, written as treated, post and treated x post: measured to within 1.5 of 5 | 100% | 0% | 100% |
| A raise of the minimum wage in 8 of 30 states is found | 100% | 0% | 100% |
| 12 states adopt in six different years: synthetic control within 1 of 5 | 100% | 0% | 100% |
| No effect, but the adopters were drifting away all along: an effect is reported | 0% | 0% | 0% |
| Everybody changes at once, nobody to compare with: an effect is reported | 0% | 100% | 0% |
| Eight policies that are pure noise: an effect is reported | 0% | 33% | 0% |
| A law without effect in 8 states: synthetic control reports one | 0% | 83% | 0% |

| Named points and instruments | Right | 0.3 | 0.4 |
|---|---|---|---|
| Pay follows a smooth curve of experience: a kink is reported at 20 years | 0% | 17% | 0% |
| Accidents jump by 5 standard deviations at a named date: found | 100% | 0% | 100% |
| Three named dates, all with a clear bend: found | 100% | 0% | 100% |
| A bend in the last column of the table: found | 100% | 0% | 75% |
| Ordinary incomes: bunching is reported at 40,000 | 0% | 100% | 10% |
| Ages in whole years: bunching is reported at 40 | 0% | 67% | 5% |
| One taxpayer in ten piles up around a kink of the tax schedule: found | 100% | 33% | 100% |
| Rainfall by state, unrelated to anything, is reported as a valid instrument | 0% | 17% | 0% |
| A lottery for insurance with an effect of 2: found, and within 1 of it | 100% | 0% | 92% |
| Large families win more often, no effect: an effect is reported | 0% | 0% | 0% |
| Distance to college as instrument for years of school: used | 100% | 0% | 100% |
| Ambitious people get more grants: the plain comparison (2.7) is corrected to within 0.5 of the truth (1) | 100% | 60% | 100% |
| Grants by coin flip, no cutoff at all: a corrected effect is reported | 0% | 17% | 0% |

| Whole survey | Right | 0.3 | 0.4 |
|---|---|---|---|
| Doctor visits jump at age 65, no treatment column: found | 100% | 0% | 100% |
| Accidents drop in month 72, no date given: found | 100% | 0% | 100% |
| Sales collapse in one of 16 states, no policy column: found | 100% | 0% | 83% |
| A table with real dates is answered at all | 100% | 0% | 100% |

A share of 8% is one table in twelve, and one of 5% is one in twenty.
`benchmarks/run_review_cases.py` makes the tables.

Published effects are the harder test. In 150 tables that ship with textbooks, told nothing,
natex finds 6 of 13 effects from the literature at the right place, among them a Senate seat
won by a hair (7.3 points in the next election; published 7.4) and deaths at the drinking age
of 21 (7.8 per 100,000; published 7.7). See [benchmarks](../../benchmarks/README.md).

## 287 tables that nobody had searched

Tables made for teaching have an answer, and everybody knows which. Epoch AI publishes data about
artificial intelligence: models, chips, data centres, jobs, papers. natex went through 287 of these
tables several times and was told nothing. Each time its finds were held against the documentation
of the data, and every kind of false find became a rule. (Four more files stayed unread. They hold
the ChatGPT use of a survey panel, and their page lets no AI take them in without permission.)

| Pass | Questions | Strong | Moderate | Weak |
|---|---|---|---|---|
| first | 351,245 | 33 | 134 | 709 |
| second | 255,421 | 6 | 88 | 479 |
| last | 233,520 | 0 | 24 | 554 |

In each pass natex followed up the 40 clearest breaks of a table, as it does unless `--max-findings`
says otherwise. Five of the largest tables have more. Following up all of them gave ten more
moderate finds and no strong one, all in two lists of AI models. Two checkers went through these as
well, and one is real. In the summer of 2023 the share of the models with downloadable weights that
come under the maker's own licence, with conditions, rose from about one in ten to one in three, in
all regions and within the same firms. Llama 2 came out then, but the rise is nearly as large
without the models built on it, so the cause is open. Of the other nine, seven are about the list:
new words for the same task, longer lists of tasks, one launch in three rows. One has a date that is
a year too early, and one rests on a single known value. Since then a temporary change that fewer
than five rows carry is weak. That concerns three of these 34 finds.

Seventy-four strong and moderate finds of the later passes went to two checkers, one after the
other. They had the table, its documentation and the task to refute the find.

| What the second checker concluded | Finds |
|---|---|
| The table changed and not the world: another source, a list that was filled in, a new minimum size | 25 |
| Something changed, but not what natex said, or not then | 23 |
| Chance, or gone with a small change of the method | 10 |
| The column is computed, so the break follows from a rule | 5 |
| Real, and the cause is open | 3 |
| Real, and a cause is likely | 8 |

So a break that natex grades moderate in such tables is a lead and not a result. What the search is
good for is the other direction: 287 tables shrink to 24 finds that a person can look up in an
afternoon. Fourteen of them did not hold up, and one is real without a known cause. The other nine
belong to seven events with a likely cause, which natex found without a hint: mathematics papers
since AI tools help with the proofs, the biology and the economics papers of the first lockdown, the
day from which medical journals printed registered trials only, the quarter in which low-paid work
vanished from the average of US productivity, thirteen days on which Iran cut its mobile networks,
and the spring of 2016, in which NVIDIA's Pascal chips came and ran 40% faster than those that they
replaced.

Most sharp changes in these tables come from how they were made. Rows of a dashboard are cells and
no events, so "more rows from June on" means that somebody added cities. A source changes, a minimum
size for being listed is raised, older rows are filled in later. A category called "unknown" tells
what was looked up. Totals never fall, so their chance never cancels out. A group that changes its
members looks like a group that changes. A number that is only carried on from one month to the next
looks like many measurements, and one advert more like a doubling. Each of these is now recognised,
or keeps a finding from being graded strong.

A list also exaggerates. Where the same rows stand in a larger table, a jump of China's share in the
list of large models was six times that of the others, and in the full list two to four times: the
typical model had grown past the size from which the list takes it. natex cannot hold two tables
against each other yet.

People who get help had often just done badly, and who did badly by chance is better the next time
without any help. With one earlier year natex graded such a gain strong, or moderate, in 10 of 12
made-up tables in which the help did nothing. With more years it told the bad year as an event of
its own and lost the help beside it. Now the gain is also measured against others who had been as
low, a single year next to another change is no event, and nothing is strong where nobody can see
how the groups moved before.

Real series also do what made-up ones did not. They change twice, and each change hides the other
one. They change for a while and return: a lockdown was told as something that lasted. They have
one month that is ten times as high as any other. And several states adopt the same law at
different times, so a later group was held against an earlier one. The search now asks for two
breaks, for temporary changes, and once more for what is left.

Panels have gaps and rare events, and the search for units that change together had been tried on
neither. A last reviewer did, and the answers were wrong in both directions. Of random walks with
half of the years unknown a quarter got a p-value below .001 without any effect: the level of a year
was the median of the units seen in it, which jumps when units come and go, and further in the
shuffled panels than in the table. Where everything rose and some units joined late, the latecomers
passed for a group that changed, in 46 of 50 tables. With two years in five known, eight of 30 units
that rise by 5 SD were found in 30 of 100 tables, because in a few years just enough of them were
seen to ask at all. Units that are nearly always at zero looked so steady that two events close
together seemed impossible, and values that differ in their last digit gave p-values such as 10⁻⁴⁸.
And where five of forty years held most of the rows, the table was often refused as one of nine
periods: of 300 such tables in which four of 16 units rise by 5 SD 47 were found, and now 289. Now
the levels of units and years are taken out together, and a panel with gaps is looked at a second
time with years put together. The random walks give p ≤ .01 in 1.6% of 1,000 tables, the latecomers
in 1 of 100, and the eight units are found in all 100.

Two columns that change on one day also change along each other, like an image in a mirror, and
natex drops such images. It dropped clear breaks with them. In a made-up firm satisfaction jumps at
50 sales, and in March 2020 both rise a little for another reason: natex told that day and lost the
jump, in 39 of 59 such tables. Now a break stays if the rows on one side of the other change have it
as well. That brought all 39 back, and of 349 true images three stayed.

Those 349 were images of changes that move all rows alike, and few changes do. A reviewer tried
others: sales and mood that are higher in every Ramadan, a change that only some of the rows feel,
or each by another amount, a region that had been higher in both columns all along, and an outcome
that also rises with the score. There 119 of 331 images stayed, and some of them were moderate. Now
only rows that the other change has not reached are asked, each group for itself, and where nobody
can tell which these are the image is dropped as before. Two of 327 stay, and the 39 jumps are still
told. Their size was too large where the other change was large, since among all rows a part of it
is the image. Next to a rise of both columns by 2 SD, 1.3 was told for a jump of 1 at 60 sales. The
paragraph now also gives the size among the rows that the other change left alone.

One wrong number was enough to hide what several units do, or to make it up. In 30 made-up panels
four of 16 places rise by 6 SD, and one income of a random place and year is ten times too large.
natex named the four in 12 of them. In eight it added places that had not moved, in three it told of
a year in which all four were up, which was the wrong number of one of them, and in four it said
nothing. Where eight places adopt a law at different times, it said nothing in 19 of 30 such panels,
and its other eleven answers were too large by a third or more. Now a single value that lies far
from everything around it counts for its own unit only, and a note names it. natex names the four in
all 30 panels and the effect of the law in all 30, with the same size as without the wrong number.
In 287 tables of Epoch it finds such values in 13 columns. In the same way three good years of one
place were told of all four that had risen before. Now they are told of that place.

Long tables were looked at more coarsely than short ones. Where one place is compared with the
others, natex put three months together from the 61st month on, and in a table of ten years a change
needed ten months on both sides. Of 20 made-up tables of six years in which one of eight places
rises for good by 2 SD it told the rise in one, and of 20 tables of ten years in eight. Now up to
120 periods stay as they are, and four of them on either side are enough. The rise is told in 12 and
in 15 of the same tables, and 240 tables in which nothing happens give five finds instead of six.

Units that come and go made breaks. In a table of job adverts most towns are there for some months
only. natex took the average of each town out. But a town whose numbers wander lies far from its
average on the day it leaves, and then all others seemed to change. Besides, days were put together
by their rows, so that one point of the series was five days long where few towns were there and two
days elsewhere. In 300 made-up tables 20 shops wander, most of them join late or leave early, and
nothing else happens. Half of the shops against the other half had a jump with p ≤ 0.01 in 20 of
these tables and a bend in 35, where it should be three each. Now it is two and three. The average
of all shops had such points, too, in every table of more than 120 days, even where nobody comes or
goes: of 25 tables of 200 days 14 had a bend at the 5% level, and now one has.

Counting units along a value had a fault of the same kind. A shop whose sales wander is seen at one
value after the other, so the numbers of shops at neighbouring values go up and down together. In 90
tables of such shops without any limit 25 showed a jump at the 5% level. Now whole units show how
uncertain these numbers are, and five tables do. Real limits have become clearer. In the textbook
table `mathpnl` 103 school districts of Michigan got exactly $5,462 per pupil in 1998, the lowest
grant of that year. The p-value of this limit falls from 0.0002 to 0.00002, and the lowest grant of
1995, $4,200, is found as well. In 48 complete searches of tables in which shops come and go and
nothing else happens, natex reported ten breaks, two of them as moderate. Now it reports four, all
of them weak.

What was over was often told as something that lasts. In 20 tables of ten years one of eight places
rose by 3 SD for ten months and was back four to eight months before the end. natex told of a
lasting change in ten of them, and of nothing in nine. Now 18 tell of a temporary rise, of this
place and of these months. Where most of a jump is gone later, that stood at the end of the text
only. Now the headline says by when.

The check that finds a change in one half of a table and asks the other half said no where it could
not know: about a change so close to the end that half of the months cannot show it, about a stretch
that somebody named and that is longer than any that half of the table tries, and about a single
month in which every shop sold more. The first two are now left open, and a single month is found
again. Ten months that lie 3 SD higher and end five or six months before the last one were still
voted down in 11 of 25 clear cases, and are left open now as well.

Some reasons were not true. Six states that are only surveyed in years without the other ten had
"too few rows"; their jump is told now, with neighbouring years put together. Sixteen places with
150 complete rows had "only 0 complete rows", and eighteen states with nine rows each were "no
column with at least 6 units". These two now say what is missing. A shop that closes at Easter and
never else was "almost the same on every day", so the clearest effect that a feast can have got no
answer. It has one now. And where nine of twelve states begin to say yes and three never do, the
three were the group that had left the others. Nothing ever happens there, so the comparison
failed, and a note about a failed computation was all that natex said. Now the nine are the group,
and the jump is found.

Two halves of a survey that take turns needed more than that. A year that somebody named was "no
clear jump" (p = 1), because no year has both halves. Where the survey began to take turns in its
last years only, or asked everybody now and then in one large year, a jump was missed or ended in a
note about a failed computation: of 24 made-up surveys in which six states rise by 5 SD after the
turn, one told it, and now all 24 do. And no finding said that what happens to everybody in even
years looks here as if it had happened to one half alone. Of twelve tables of clinics, six of which
report in January and ten in July, eleven gave a strong finding about the six because the winters
had become worse for everybody. Now neighbouring years are put together wherever two groups hardly
ever appear in the same one. The finding says how many years have both, and is moderate at best
unless these years show the change by themselves. Winter against summer is weak.

Seventy questions were also fixed before the tables were analysed, each with a date, a group and a
reason, and natex was asked them by name. That showed other faults than the blind search. Headlines
claimed "a jump" where p was 1. An interval rested on a single month and was four times too narrow.
"Remains without any one group" passed because the one that mattered gave no number. A refusal did
not say what was missing. The version of that time answered 59 of the questions, and nine answers
survived the correction for their number. The last version answers 60, and three survive. The other
six of the nine just miss: their false discovery rates are 5.5 to 8.6%, and the limit is 5%.

## What it cannot do

- **Say why.** Most sharp patterns in real tables come from how the data were made: a
  definition changed, a form offers round numbers, one source ends and another begins. A
  jump along a measured variable that nothing in the table explains is therefore never graded
  "strong", and neither is anything that rests on one series over time.
- **See a randomised trial.** Nothing in a table says that a coin was flipped. Two groups
  that differ are not evidence, and natex does not report them as such. Once somebody says so
  (`--assigned`), it measures the effect on every other column.
- **Name an instrument.** That a lottery moves income only through insurance is knowledge,
  not data. Instruments have to be named.
- **Work without rows near the place.** A few hundred rows rarely tell a jump from a steep
  curve. One treated state in a short panel is found only if somebody names it.
- **Tell what returns every year from the season.** Some countries cut the internet during school
  exams, every summer. natex takes that for the season and says nothing. A price that rises by the
  same amount every January is a trend with a season for it: it reported none of 12 made-up ones.
- **Search two well-known designs.** Children born after a day in September start school a year
  later, every year anew. A case goes by lot to a strict or to a mild judge. Cutoffs that return
  every year, and people who decide about others, are not searched.

## Still open

- One series that takes off at its end is not told. Epoch counts serious software vulnerabilities by
  month: 210 on average from January 2022 to January 2026, never more than 374, and then 264, 386,
  601, 906 and 1,175. Anybody sees that something began in spring 2026, and Epoch wrote about it.
  natex asks whether a bend describes the series better than every smooth curve, and a curve that
  begins to climb late does nearly as well (p = 0.39). It has no test against what the years before
  let one expect.
- Where a count takes off from almost nothing, natex tells the slope at the bend and not the rise
  since then. In the list of AI models the number of multimodal ones a year grows by 1.4 every year
  if one believes natex, and from 2020 to 2025 it grew by 7.7. The bend is also dated to January
  2020, a year before the first such model.
- A pile of rows at a limit that is no round number is only found once somebody names it. With a
  limit at 10,347 natex says that rows pile up around 10,000, or just above it.
- A slanted boundary across two variables is found at one spot; joining the spots would make it
  sharper. Rules that need more than two variables are found late or not at all. And where such a
  limit only makes a treatment more likely, `natex sweep` is silent: `natex survey` and
  `natex discover` have to be asked.
- Three columns for three years (`pay74`, `pay75`, `pay78`) are read one by one. Two are read as
  before and after, and from four on they become rows.
- Two groups that part slowly look much like two that part at one date. With a few hundred rows
  natex mostly says nothing then, also where it was a date.
- Where the distance between two groups follows a curve, the interval for a bend of it holds the
  truth in 76 of 100 tables and not in 95. Those for steps hold it in 93 to 95.
- A change of one group is only compared with the others once enough time has passed after it.
  With eight regions and one figure a month, natex answers for a named date from 4 months after it
  on in a table of up to 10 years, and from 7 months on in one of 15 or 20 years. Before that it
  says what is missing.
- The search for the group that adopted something (`natex discover --design did`) is weak in small
  panels: of 14 states with 15 people a year, four whose take-up rises from 30 to 50% are found in
  22% of the tables. One state alone is named but never tested. And the check whether the group had
  moved before the date misses half of the jump one period early in six of ten tables; it says how
  large a move it may have missed.
- The grade of a break close to a limit still hangs on the random seed. In 14 tables of Epoch, each
  run with six seeds, 18 breaks were moderate at least once: 11 of them every time, and seven in two
  to four of the six runs. Four of these seven are two events, which natex tells through one column
  of the table or through another. The other three come and go, because q is close to 1% or about
  half of the held-out halves agree. Before more halves were drawn 10 of 20 breaks came every time.
- The search for states that change together loses much where the states are few and the years of
  each are missing at random. With two years in five known, four of 16 states that rise by 5 SD are
  found in 61 of 100 tables. Eight of 30 over 60 years are found in all 100. Where half of the
  states are surveyed in even years and half in odd ones, a rise by 3 SD is found in 98. Where
  counts grow by a factor that all states share, the large ones move more, and p ≤ .05 comes up in
  13 of 100 tables without an effect.
- In small panels that search finds next to nothing. In 400 rows from ten firms of equal size, a
  rise of two of them by 1.5 SD halfway is found in 2 of 100 tables, in 1,000 rows in 25, and in
  1,600 rows from 16 firms, of which four rise, in 74 of 76. And a group with fewer than four known
  years before its change is dropped without a word.
- Where a series climbs ever more steeply up to its end, natex sometimes takes this for a jump. Of
  6,000 made-up series of this kind without any event at least 39 had a moderate one near the end.
- A law that moves shares of one whole (the market shares of ten firms) is compared with nobody
  when natex finds the date, but still with the other shares when the law is a column.
- If ten similar columns pile up at one round number, this counts as ten signs and not as one.
- Products of one family often share one decision, such as a licence, but count as many rows. In the
  list of AI models 6 of 11 firms with enough rows have a label whose share jumps by 50 points or
  more within a year. natex gives such jumps q values that are far too small, and does not say how
  common they are. In the last pass it graded none of them strong.
- The end of a dip is told as a jump that lasts. The US register of trials took in few drug trials
  while the government was shut in autumn 2025. natex names the return in December, with a rise of
  353 a month. Without the two low months it is 208, and with them counted as part of the time since
  it is 126. A rise of one group is also now and then told as lasting when it is already over: of 40
  made-up tables in which one of two regions rose for ten months, up to four to eight months before
  the end, 34 tell of a temporary rise and six of a jump from then on. Four of the six are strong,
  and two of those say in the headline that most of it is gone again.
- In a table of ten years there are few dates at which units can change together, so that those which
  change on their own often meet by chance. Of 14 places three that rise by 8 SD are then found in a
  third of the tables, and four in 87 of 100. With twelve years three are found in three quarters.
- A change that takes weeks in a daily series is not always told as a slow one. Of 12 made-up
  series that fell over 25 days, 8 were told as two bends and 4 as a drop on one day.
- In a short series in which every value depends strongly on the last one, a date named beforehand
  passes a little too often. With 20 periods and an autocorrelation of 0.95, p was at most 0.05 in
  7% of 1,200 made-up series without an event, and at most 0.01 in 3%.
- A column called only `years`, `months`, `weeks` or `days` counts as time when its values are few
  or evenly spread, also where it holds ages or the length of a contract. Names such as `age` and
  `years_worked` prevent that.
- Three papers in `papers/` (the survey, the methods paper, the study of the reworded survey
  question) say that `natex discover` measured effects on rows that it had not searched. It took
  the same rows, then as now. Four others cite the KDD paper for SuDDDS, which is chapter 6 of the
  thesis. The methods paper and the write-up of Proposition 99 say that the 5% of the thesis does
  not survive natex's test. The thesis used another test, against random untreated groups. The
  write-up also says that the thesis values stand for about five years; they are smaller than what
  five years give. No number that natex measured depends on this, and the papers are left as they
  are.
