# Reproduce descriptive statistics and visualizations for SU Women's Lacrosse 2023
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)

# Load dataset
df = pd.read_csv('data/lacrosse_2023.csv')

# Split 'gp - gs' into separate columns
gp_gs_split = df['gp - gs'].str.split('-', expand=True)
df['GP'] = gp_gs_split[0].astype(int)
df['GS'] = gp_gs_split[1].astype(int)

# Calculate shooting percentage if missing
if 'sh%' not in df.columns:
    df['sh%'] = df['g'] / df['sh'] * 100

# Basic descriptive statistics
desc_stats = df[['g','A','pts','sh','GB','to','ct','dc']].describe()
print("Descriptive Statistics:")
print(desc_stats)

# Top 5 players by goals
print("\nTop 5 Players by Goals:")
print(df[['Player','g']].sort_values(by='g', ascending=False).head())

# Top 5 by assists
print("\nTop 5 Players by Assists:")
print(df[['Player','A']].sort_values(by='A', ascending=False).head())

# Plot goals distribution
plt.figure(figsize=(10,6))
sns.histplot(df['g'], bins=10, kde=True)
plt.title("Goals Distribution per Player")
plt.xlabel("Goals")
plt.ylabel("Count")
plt.savefig('outputs/goals_distribution.png')
plt.close()

# Plot assist-to-goal ratio
df['AssistToGoal'] = df['A'] / df['g']
plt.figure(figsize=(12,6))
sns.barplot(x='Player', y='AssistToGoal', data=df)
plt.xticks(rotation=90)
plt.title("Assist-to-Goal Ratio by Player")
plt.ylabel("Assist / Goal")
plt.tight_layout()
plt.savefig('outputs/assist_to_goal_ratio.png')
plt.close()
