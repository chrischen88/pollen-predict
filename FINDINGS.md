# Can winter weather predict when pollen season starts?

**Not usefully, using CDC's season start dates.** We tried to predict how early or late pollen season would start at US sites, using only what was known by February 15. On 2020-2024, neither ridge regression nor XGBoost beat a simple guess: that the season will start on its past average date.

That simple guess was off by 18.5 days on average. XGBoost was off by 19.6 and ridge by 19.7.

**The tree results come with a serious warning.** We later found that most tree "start dates" mainly show when a station began counting, not when pollen season began. So the main test can't tell us whether winter weather predicts tree pollen. A follow-up with cleaner dates gave a small gain that could be chance. The weed results don't have this problem.

**A 7-day forecast did work.** Recent pollen counts clearly improved predictions of when tree pollen would first reach high. Weather and XGBoost didn't add anything clear.

## The question

It's February 15. For a given site and pollen type, how many days early or late will the season start compared with its past average?

Seasons that had already started by February 15 were left out, since there was nothing left to predict.

## The data

- **Pollen:** CDC's yearly season summaries for 116 US sites, 2003-2024. They cover trees and weeds as two broad groups. CDC left out grass.
- **Weather:** daily highs, lows and rainfall from one nearby NOAA station per site. Stations were a typical 6 miles away and had data for 99% of winter days on average.

| Step | Seasons left |
|---|---|
| Seasons with a known start date | 2,350 |
| Started after February 15 | 1,558 |
| Had at least 3 earlier seasons to average | 1,080 |

Those 1,080 seasons come from 85 sites. We trained on 863 seasons through 2019 and tested on 217 from 2020-2024.

## What we compared

1. **Past average:** predict the usual start date. This is the baseline to beat.
2. **Ridge regression:** a simple linear model.
3. **XGBoost:** a small model made of many shallow decision trees.

Both models used the site, the pollen type, the past average start and four weather features: average temperature, total rainfall, days since the last freeze, and growing degree days (a measure of built-up warmth).

We also ran ridge without weather, to see how much the weather added. Model settings were chosen using training years only, and the test years were scored once, at the end.

## Results

Average error in days on the 2020-2024 test. Lower is better.

| Model | All (217) | Trees (88) | Weeds (129) |
|---|---|---|---|
| **Past average** | **18.5** | **13.9** | **21.7** |
| Ridge without weather | 19.2 | 14.7 | 22.2 |
| XGBoost | 19.6 | 14.1 | 23.3 |
| Ridge | 19.7 | 16.7 | 21.7 |

**No model beat the past average.** The overall gaps are small enough to be chance: ridge could plausibly be anywhere from 3 days worse to half a day better. So we can't say the models are truly worse, only that nothing suggests they're better.

**Weather didn't help.** Adding it to ridge raised the overall error by about half a day, which could be chance. For trees it raised the error by 2 days, which is less likely to be chance.

**A promising early result didn't last.** When we checked the models on 2014-2019, ridge beat the past average by 1.2 days. About 1 day of that came from the site, pollen type and past average, not the weather. On the test years, the gain was gone.

## Two ideas that didn't help

We tried both on training years only, before the final test.

- **Comparing each winter with the site's normal,** instead of using raw temperatures and rainfall. Ridge's error stayed at 15.4 days.
- **Moving the cutoff to March 15.** On the same 298 seasons, ridge's error was 15.2 days with weather to February 15 and 15.3 with weather to March 15.

## Why it didn't work

After the final test, we checked the possible reasons using CDC's [daily pollen counts](https://data.cdc.gov/d/435k-2whj) and [its paper on the method](https://www.mdpi.com/2073-4433/17/7/635). No model was changed.

### Tree start dates often show when counting began: confirmed

CDC marks a season's start using three pollen-positive counts in a row and skips days when nobody counted. If pollen is already in the air when a station starts counting, the "start" is just the first few days of counting.

| Seasons we modelled | Trees | Weeds |
|---|---|---|
| Pollen was already present at the year's first count, with no zero count before the start | 78% | 4% |
| Typical time from first count to "start" | 2 days | 84 days |
| Link between first count day and "start" (correlation within each site) | 0.72 | 0.12 |

A winter weather model can't be expected to predict when a station opens for the year.

### The pattern shifted: confirmed for trees, with a likely cause

At the 30 tree sites with seasons in both periods, counting began about 10 days later in 2020-2024 than before, and "starts" came about 8 days later. Sites where counting moved more tended to have starts that moved more (correlation 0.77). So much of the shift probably came from the counting schedule, not the plants.

The shift explains why ridge did worse than the past average overall, but not why it failed to win. With each model's average error for trees and weeds removed, ridge and the past average tie at 18.5 days.

### The dates are noisy: supported

Sites within 250 miles share much of the same weather, so their early and late years should roughly match. They barely do: the correlation is 0.11 for trees and 0.16 for weeds.

### February 15 is too early: some support

Temperature in the 45 days before a site's usual start is linked to tree starts more strongly than winter temperature is: -0.30 compared with -0.13. In the 40 training seasons where a zero count came before the start, it's -0.46, but that's a small group.

Our March 15 experiment found no gain, but it used the same flawed tree dates, so it doesn't settle the question.

### Would better dates have saved the models? Not in the tests we could run

We repeated the training-year validation with cleaner start dates. Weather up to February 15 still added no clear improvement. For weeds that's a reasonable test. For trees, only about 25 clean seasons were left to score, which is too few to tell. Defining the start as the first moderate or high pollen level didn't clearly help either.

### The groups are too broad: can't be tested

CDC publishes only combined tree and weed counts, not counts by species.

## Follow-up: a better tree target gave a weak, inconclusive gain

We then built a cleaner tree target from the daily counts: the first day of high tree pollen, kept only when a lower count was seen in the 7 days before.

On training years only (166 seasons, 2014-2019), winter weather up to February 15 did help. Ridge was off by 12.0 days, compared with 13.9 for both the past average and ridge without weather. XGBoost was off by 13.0, so it still didn't beat ridge.

When we swapped in weather from random years, the gain mostly disappeared, as it should if the weather signal is real. But part of the gain could come from stations starting to count earlier after warm winters. 

We then tested it once on 79 tree seasons from 2020-2024:

| Model | Average error in days |
|---|---|
| **Ridge** | **14.3** |
| Ridge without weather | 14.8 |
| XGBoost | 15.5 |
| Past average | 15.6 |

Ridge came first, but **the result is inconclusive.** Weather added only 0.4 days, which could easily be chance. Ridge's 1.3-day lead over the past average depends on one site, Las Vegas (UNLV). Without it, ridge does slightly worse than the past average.

`DESIGN.md` has the details.

## A 7-day forecast works better

Finally, we asked a shorter-range question: on a day when tree pollen was counted and hasn't been high yet this year, will it reach high in the next 7 days?

We scored each model's predicted chances with the Brier score, which measures how far they are from what happened. This is the one-time test on 2020-2024:

| Brier score (lower is better) | All sites (1,392 days) | Without La Jolla (1,368 days) |
|---|---|---|
| Time of year only (baseline) | 0.192 | 0.191 |
| **Logistic with counts** | **0.160** | **0.158** |
| Logistic with counts and weather | 0.158 | 0.158 |
| XGBoost with counts and weather | 0.160 | 0.162 |

**Recent pollen counts clearly help.** They improved on knowing only the time of year by about 17%, and the result holds however we checked it. This is the only improvement in the project that held up on later years.

**Weather and XGBoost added nothing clear.** In validation, weather looked helpful, but about 90% of that gain came from one warm site, La Jolla, where pollen is almost never high within a week.

**It's a modest forecast.** If logistic regression with counts warns whenever the chance is 50% or more, it's right about 8 times in 10. But it catches only 18% to 31% of the days followed by high pollen, depending on whether La Jolla is included when building the model.

## Limits

- **This is one dataset and one set of features.** It doesn't show that weather has no effect on pollen, only that these winter summaries didn't improve these predictions.
- **The results mostly describe cooler places.** The February 15 rule removed 47% of tree seasons with a known start, mostly at warm sites.
- **There are only five test years.** Sites in the same year share much of the same weather, so the real uncertainty is larger than the ranges above suggest.
- **Results for single cities are rough.** Most of the 49 test sites had five or fewer test seasons.
- **We couldn't fully reproduce CDC's start dates.** Our version of the rule matches 70% of the modelled tree dates and 83% of the weed dates exactly. The table above doesn't depend on it, because it uses CDC's own dates and counts.
- **We checked the reasons after seeing the results,** so treat them as explanations, not as new tests.

## What to try next

- **Add real weather forecasts** to the 7-day model. It only sees past weather, but the coming week's weather may matter more. This needs archived forecasts, because using the weather that actually happened would be cheating.
- **Wait for more seasons.** 2020-2024 has now been used for all three tests, so a fair new test needs later years.

## More detail

- `README.md` explains how to run the project.
- `DESIGN.md` explains each decision and gives the full validation results.
- `python -m src.evaluate` prints the main test results by city and by year.
- `python -m src.trees` repeats the tree follow-up on training years.
