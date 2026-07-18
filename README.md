# F1 Driver Performance Rating System

A Python tool that builds a comprehensive multi-factor performance rating 
for every Formula 1 driver in the 2026 season, accounting for qualifying 
pace, race performance, points scored, overtaking ability, and teammate 
comparison.

## What it does

This script loads qualifying and race data from every 2026 Grand Prix and 
produces six charts:

- Overall driver performance rating — weighted multi-factor score out of 100
- One-lap pace score — based on average qualifying position
- Race performance score — based on average finishing position
- Top 5 drivers radar chart — comparing all five dimensions simultaneously
- Teammate qualifying battle — who beats their teammate normalised for car pace
- Score breakdown — stacked bar showing weighted contribution of each factor

## Scoring Methodology

| Factor | Weight | Metric |
|---|---|---|
| One-lap Pace | 25% | Average qualifying position |
| Race Performance | 25% | Average finishing position |
| Points Score | 20% | Average points per race |
| Overtaking | 15% | Average positions gained race vs grid |
| Teammate Beat | 15% | Qualifying delta vs teammate |

## Example Output

![Driver Performance](driver_performance.png)

Kimi Antonelli scores highest overall at ~95/100 — reflecting dominance 
across all five categories. Lewis Hamilton ranks second despite being 
third in the championship, with his pace score particularly high. 
Verstappen's strong overtaking score reflects consistent position gains 
despite Red Bull's qualifying struggles in 2026.

## Tech Stack

- Python
- [FastF1](https://github.com/theOehrly/Fast-F1) — official F1 timing data
- Matplotlib — dashboard visualisation
- Pandas — multi-race data aggregation
- NumPy — normalisation and scoring calculations

## How to Run

1. Install dependencies: `pip install fastf1 matplotlib pandas numpy`
2. Run the script: `python driver_performance.py`
3. Dashboard will display and save as `driver_performance.png`

## Why This Project

Championship standings alone don't reflect true driver ability — a driver 
in a dominant car will score more points regardless of talent. This rating 
system attempts to isolate driver performance from car performance by 
incorporating teammate comparisons and position gain metrics, giving a 
more accurate picture of who the best drivers really are.

## Author

Hamna Shahzad — Electrical Engineering Student | Aspiring Motorsport Engineer
