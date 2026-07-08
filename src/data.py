from sklearn.datasets import fetch_20newsgroups
import pandas as pd
import os

os.makedirs('../data', exist_ok=True)

categories = [
    'comp.graphics',
    'rec.autos',
    'sci.space',
    'soc.religion.christian',
    'talk.politics.mideast'
]

newsgroups = fetch_20newsgroups(
    subset='all',
    categories=categories,
    shuffle=True,
    random_state=42
)

df = pd.DataFrame({
    'text': newsgroups.data,
    'label': newsgroups.target
})

df['label_name'] = df['label'].map(lambda x: categories[x])

df.to_csv('../data/newsgroups.csv', index=False)

print(f'saved {len(df)} texts to data/newsgroups.csv')
print(f'classes: {categories}')
print('\ndistribution:')
print(df['label_name'].value_counts())