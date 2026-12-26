import pandas as pd

df = pd.DataFrame(
    {"a": [1, 2, 3],
     "b": [4, 5, 6],
     "c": [7, 8, 9]},
     index = [1, 2, 3]
)

print(df)

melted_df = pd.melt(df)
print("\nMelted:")
print(melted_df)

pivoted_df = pd.pivot(columns="variable", values="value", data=melted_df)
print("\nPivoted:")
print(pivoted_df)


df1 = pd.DataFrame(
    [[1, 2, 3],
     [4, 5, 6],
     [7, 8, 9]]
)
print("\nRandom df 1:")
print(df1)

df2 = pd.DataFrame(
    [[11, 12, 13],
     [14, 15, 16],
     [17, 18, 19]]
)
print("\nRandom df 2:")
print(df2)

concat_by_row = pd.concat([df1, df2])
print("\nConcatenated df1, df2 by rows:")
print(concat_by_row)

concat_by_column = pd.concat([df1, df2], axis=1, ignore_index=True)
print("\nConcatenated df1, df2 by columns:")
print(concat_by_column)

concat_by_column_sorted = concat_by_column.sort_values(by=0, ascending=False)
print("\nSorting the concat:")
print(concat_by_column_sorted)

rename_first_column = concat_by_column_sorted.rename(columns = {0 : 'one', 1 : 'two'})
print("\nRenaming the columns:")
print(rename_first_column)

sorting_index = rename_first_column.sort_index()
some_random_rows = rename_first_column.iloc[[2, 0]]
reseting_index = some_random_rows.reset_index()
print("\nRandom rows:")
print(some_random_rows)
#print("\nSorted index df:")
#print(sorting_index)
print(reseting_index)

print(reseting_index.drop(columns=['two']))

print(reseting_index.iat[0, 5])