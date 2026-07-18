import fastf1
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
import numpy as np
import os

# Setup cache
os.makedirs('f1_cache', exist_ok=True)
fastf1.Cache.enable_cache('f1_cache')

# F1 Points system
POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10,
          6: 8, 7: 6, 8: 4, 9: 2, 10: 1}

# 2026 races
races = [
    'Australia', 'China', 'Japan',
    'Miami', 'Canada', 'Monaco',
    'Spain', 'Austria'
]

# Driver-team mapping (for car pace normalisation)
driver_teams = {
    'RUS': 'Mercedes', 'ANT': 'Mercedes',
    'LEC': 'Ferrari', 'HAM': 'Ferrari',
    'VER': 'Red Bull', 'HAD': 'Red Bull',
    'NOR': 'McLaren', 'PIA': 'McLaren',
    'GAS': 'Alpine', 'COL': 'Alpine',
    'SAI': 'Williams', 'ALB': 'Williams',
}

driver_colors = {
    'RUS': '#00D2BE', 'ANT': '#00A19C',
    'LEC': '#DC0000', 'HAM': '#B0B0B0',
    'VER': '#FF8700', 'HAD': '#FF6600',
    'NOR': '#FF4500', 'PIA': '#FFD700',
    'GAS': '#0090FF', 'COL': '#00BFFF',
    'SAI': '#00FF7F', 'ALB': '#7FFF00',
}

print("Loading performance data...")

all_results = []
qualifying_data = []

for race in races:
    try:
        # Race results
        r_session = fastf1.get_session(2026, race, 'R')
        r_session.load(telemetry=False, weather=False, messages=False)
        results = r_session.results[['Abbreviation', 'Position',
                                      'GridPosition']].copy()
        results['Position'] = pd.to_numeric(results['Position'],
                                             errors='coerce')
        results['GridPosition'] = pd.to_numeric(results['GridPosition'],
                                                  errors='coerce')
        results['Points'] = results['Position'].map(POINTS).fillna(0)
        results['PositionGain'] = (results['GridPosition'] -
                                   results['Position'])
        results['Race'] = race
        all_results.append(results)

        # Qualifying results
        q_session = fastf1.get_session(2026, race, 'Q')
        q_session.load(telemetry=False, weather=False, messages=False)
        q_results = q_session.results[['Abbreviation', 'Position']].copy()
        q_results.columns = ['Abbreviation', 'QualPosition']
        q_results['QualPosition'] = pd.to_numeric(
            q_results['QualPosition'], errors='coerce')
        q_results['Race'] = race
        qualifying_data.append(q_results)

        print(f"Loaded {race}")
    except Exception as e:
        print(f"Skipped {race}: {e}")

# Combine data
race_df = pd.concat(all_results, ignore_index=True)
qual_df = pd.concat(qualifying_data, ignore_index=True)

# Merge race and qualifying
merged = race_df.merge(qual_df, on=['Abbreviation', 'Race'], how='left')
merged['Team'] = merged['Abbreviation'].map(driver_teams)

# ── Performance Metrics ──
drivers_of_interest = list(driver_teams.keys())
merged = merged[merged['Abbreviation'].isin(drivers_of_interest)]

# Aggregate by driver
summary = merged.groupby('Abbreviation').agg(
    avg_race_pos=('Position', 'mean'),
    avg_qual_pos=('QualPosition', 'mean'),
    avg_grid_pos=('GridPosition', 'mean'),
    avg_points=('Points', 'mean'),
    avg_pos_gain=('PositionGain', 'mean'),
    total_points=('Points', 'sum'),
    races=('Race', 'count')
).reset_index()

summary = summary[summary['races'] >= 3]
summary['Team'] = summary['Abbreviation'].map(driver_teams)

# ── Teammate comparison (normalise for car pace) ──
teammate_delta = []
for _, row in summary.iterrows():
    team = row['Team']
    teammates = summary[summary['Team'] == team]
    if len(teammates) > 1:
        team_avg_qual = teammates['avg_qual_pos'].mean()
        delta = team_avg_qual - row['avg_qual_pos']
        teammate_delta.append(delta)
    else:
        teammate_delta.append(0)

summary['TeammateQualDelta'] = teammate_delta

# ── Scoring System (0-100) ──
def normalise(series, higher_better=True):
    if series.max() == series.min():
        return pd.Series([50] * len(series), index=series.index)
    norm = (series - series.min()) / (series.max() - series.min())
    return norm * 100 if higher_better else (1 - norm) * 100

# Individual scores
summary['pace_score'] = normalise(summary['avg_qual_pos'],
                                   higher_better=False)
summary['race_score'] = normalise(summary['avg_race_pos'],
                                   higher_better=False)
summary['overtaking_score'] = normalise(summary['avg_pos_gain'],
                                         higher_better=True)
summary['points_score'] = normalise(summary['avg_points'],
                                     higher_better=True)
summary['teammate_score'] = normalise(summary['TeammateQualDelta'],
                                       higher_better=True)

# Overall rating (weighted)
summary['overall_rating'] = (
    summary['pace_score'] * 0.25 +
    summary['race_score'] * 0.25 +
    summary['points_score'] * 0.20 +
    summary['overtaking_score'] * 0.15 +
    summary['teammate_score'] * 0.15
)

summary = summary.sort_values('overall_rating', ascending=False)

# ── Plotting ──
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('F1 2026 Driver Performance Rating System\nMulti-Factor Analysis',
             fontsize=14, fontweight='bold')

colors = [driver_colors.get(d, '#888888')
          for d in summary['Abbreviation']]

# --- Plot 1: Overall rating ---
ax1 = axes[0, 0]
bars = ax1.barh(summary['Abbreviation'],
                summary['overall_rating'],
                color=colors, edgecolor='none', height=0.6)
ax1.set_xlabel('Overall Rating (0-100)', fontsize=10)
ax1.set_title('Overall Driver Performance Rating\n(Weighted Multi-Factor Score)',
              fontsize=11)
ax1.set_xlim(0, 100)
ax1.grid(True, alpha=0.3, axis='x')
ax1.invert_yaxis()
for bar, val in zip(bars, summary['overall_rating']):
    ax1.text(val + 0.5, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}', va='center', fontsize=9, color='white')

# --- Plot 2: Pace score (qualifying) ---
ax2 = axes[0, 1]
bars2 = ax2.barh(summary['Abbreviation'],
                 summary['pace_score'],
                 color=colors, edgecolor='none', height=0.6)
ax2.set_xlabel('Pace Score (0-100)', fontsize=10)
ax2.set_title('One-Lap Pace Score\n(Based on Qualifying Position)',
              fontsize=11)
ax2.set_xlim(0, 100)
ax2.grid(True, alpha=0.3, axis='x')
ax2.invert_yaxis()
for bar, val in zip(bars2, summary['pace_score']):
    ax2.text(val + 0.5, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}', va='center', fontsize=9, color='white')

# --- Plot 3: Race score ---
ax3 = axes[0, 2]
bars3 = ax3.barh(summary['Abbreviation'],
                 summary['race_score'],
                 color=colors, edgecolor='none', height=0.6)
ax3.set_xlabel('Race Score (0-100)', fontsize=10)
ax3.set_title('Race Performance Score\n(Based on Average Finishing Position)',
              fontsize=11)
ax3.set_xlim(0, 100)
ax3.grid(True, alpha=0.3, axis='x')
ax3.invert_yaxis()
for bar, val in zip(bars3, summary['race_score']):
    ax3.text(val + 0.5, bar.get_y() + bar.get_height()/2,
             f'{val:.1f}', va='center', fontsize=9, color='white')

# --- Plot 4: Radar chart ---
ax4 = axes[1, 0]
categories = ['Pace', 'Race\nPerf', 'Points', 'Overtaking', 'Teammate\nBeat']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

ax4 = plt.subplot(2, 3, 4, polar=True)
top_drivers = summary.head(5)['Abbreviation'].tolist()

for driver in top_drivers:
    row = summary[summary['Abbreviation'] == driver].iloc[0]
    values = [
        row['pace_score'],
        row['race_score'],
        row['points_score'],
        row['overtaking_score'],
        row['teammate_score']
    ]
    values += values[:1]
    color = driver_colors.get(driver, '#888888')
    ax4.plot(angles, values, 'o-', linewidth=2,
             color=color, label=driver)
    ax4.fill(angles, values, alpha=0.1, color=color)

ax4.set_xticks(angles[:-1])
ax4.set_xticklabels(categories, fontsize=9)
ax4.set_ylim(0, 100)
ax4.set_title('Top 5 Drivers Radar Chart\nMulti-Factor Comparison',
              fontsize=11, pad=20)
ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=9)
ax4.grid(True, alpha=0.3)

# --- Plot 5: Teammate comparison ---
ax5 = axes[1, 1]
bars5 = ax5.barh(summary['Abbreviation'],
                 summary['TeammateQualDelta'],
                 color=['#00AA44' if v > 0 else '#FF3333'
                        for v in summary['TeammateQualDelta']],
                 edgecolor='none', height=0.6)
ax5.axvline(x=0, color='white', linewidth=1.5)
ax5.set_xlabel('Qualifying Positions vs Teammate\n(Positive = Faster)',
               fontsize=10)
ax5.set_title('Teammate Qualifying Battle\n(Normalised for Car Pace)',
              fontsize=11)
ax5.grid(True, alpha=0.3, axis='x')
ax5.invert_yaxis()

# --- Plot 6: Score breakdown stacked ---
ax6 = axes[1, 2]
score_cols = ['pace_score', 'race_score', 'points_score',
              'overtaking_score', 'teammate_score']
score_labels = ['Pace (25%)', 'Race (25%)', 'Points (20%)',
                'Overtaking (15%)', 'Teammate (15%)']
score_colors_bar = ['#00D2BE', '#FF8700', '#FFF200',
                    '#00AA44', '#DC0000']

weighted_scores = summary.copy()
weighted_scores['pace_w'] = weighted_scores['pace_score'] * 0.25
weighted_scores['race_w'] = weighted_scores['race_score'] * 0.25
weighted_scores['points_w'] = weighted_scores['points_score'] * 0.20
weighted_scores['overtaking_w'] = weighted_scores['overtaking_score'] * 0.15
weighted_scores['teammate_w'] = weighted_scores['teammate_score'] * 0.15

weighted_cols = ['pace_w', 'race_w', 'points_w',
                 'overtaking_w', 'teammate_w']

bottom = np.zeros(len(weighted_scores))
for col, label, color in zip(weighted_cols, score_labels, score_colors_bar):
    values = weighted_scores[col].values
    ax6.barh(weighted_scores['Abbreviation'], values,
             left=bottom, label=label,
             color=color, edgecolor='none',
             height=0.6, alpha=0.85)
    bottom += values

ax6.set_xlabel('Weighted Score Contribution', fontsize=10)
ax6.set_title('Score Breakdown by Category\n(Weighted Contribution)',
              fontsize=11)
ax6.legend(fontsize=8, loc='lower right')
ax6.grid(True, alpha=0.3, axis='x')
ax6.invert_yaxis()

plt.tight_layout()
plt.savefig('driver_performance.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n=== 2026 DRIVER PERFORMANCE RATINGS ===")
print(f"{'Driver':<8} {'Overall':>8} {'Pace':>8} "
      f"{'Race':>8} {'Points':>8} {'Overtake':>10}")
print("-" * 55)
for _, row in summary.iterrows():
    print(f"{row['Abbreviation']:<8} "
          f"{row['overall_rating']:>8.1f} "
          f"{row['pace_score']:>8.1f} "
          f"{row['race_score']:>8.1f} "
          f"{row['points_score']:>8.1f} "
          f"{row['overtaking_score']:>10.1f}")
