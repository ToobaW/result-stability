# User test: can a researcher who has never seen the tool use it?

Thirty minutes, one person at a time, at their own computer or yours. Five people find most of the large problems.

## Who

Researchers who analyse data. Try to have both people who program and people who do not. Write down their field and how often they write code, not their name.

## Before you start

Say this:

> I am testing the tool, not you. If something is unclear, that is the tool's mistake. Please say aloud what you are thinking. You can stop at any time, and I will not write down your name. May I take notes, and may I record the screen?

Open `result-stability app examples/first`. Do not explain how it works.

## Tasks

| Task | Done when | Minutes allowed |
|---|---|---|
| 1. Check the analysis in `compare.py` | the report is open | 8 |
| 2. Say in your own words what the report tells you | they name what holds and what does not | 3 |
| 3. Check `compare_with_mistake.py` and say what may be wrong | they say that it depends on the order of the rows | 8 |
| 4. Would you use this on your own data? What would stop you? | | 5 |

Help only when the time is over. Write down the exact words when they hesitate.

## What to measure

- **Success:** done alone, done with help, or not done, for each task.
- **Time** for each task, from reading it to finishing it. Report the middle value and the slowest person.
- **Understanding:** right, partly right or wrong, for tasks 2 and 3. A report that people misread is worse than none.
- **Ease of use:** the ten questions of the System Usability Scale (Brooke, 1996), from 1 "strongly disagree" to 5 "strongly agree". For odd questions count the answer minus 1, for even questions 5 minus the answer, add up and multiply by 2.5. The result is between 0 and 100; the average over many products is about 68.

## Notes

| Person | Field | Writes code | Task 1 | Task 2 | Task 3 | Minutes (1, 3) | Scale | Where they got stuck |
|---|---|---|---|---|---|---|---|---|
| A | | | | | | | | |
| B | | | | | | | | |

## Afterwards

List every problem, how many people had it and how bad it was. Fix the worst one, then test again with new people.
