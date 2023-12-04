import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

data = {
    'Number of Crowns': [0, 430, 1232, 2200],
    'Box Recall': [0, 0.1904, 0.381, 0.6174],
    'Box Accuracy': [0, 0.05714, 0.0982, 0.1734]
}

df = pd.DataFrame(data)

sns.set(style="darkgrid")

# Create a figure and axis for the first y-axis (Box Recall)
fig, ax1 = plt.subplots(figsize=(10, 10))

sns.lineplot(data=df, x='Number of Crowns', y='Box Recall', ax=ax1, color='b', label='Box Recall')
ax1.set_xlabel('Number of Crowns')
ax1.set_ylabel('Box Recall', color='b')
ax1.tick_params(axis='y', labelcolor='b')

# Create a second y-axis for Box Accuracy
ax2 = ax1.twinx()

sns.lineplot(data=df, x='Number of Crowns', y='Box Accuracy', ax=ax2, color='r', label='Box Accuracy')
ax2.set_ylabel('Box Accuracy', color='r')
ax2.tick_params(axis='y', labelcolor='r')

# Combine legends for both axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ("Box accuracy", "Number of crowns")
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

# Set a common x-axis label
ax1.set_xlabel('Number of Tree Crowns')

# Show the plot
plt.show()
