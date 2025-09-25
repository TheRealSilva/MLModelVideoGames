import matplotlib.pyplot as plt
import pandas as pd
import sklearn.datasets
import sklearn.model_selection
import sklearn.svm
from sklearn.model_selection import train_test_split, StratifiedKFold
import numpy as np

video_games_dataset = pd.read_csv('vgsales.csv')

print(video_games_dataset)

#TODO filter this to certain platform


# our y target represents the platform
target_platforms = ['PS4','XOne','PC', 'PS3','X360']

video_games_dataset = video_games_dataset[video_games_dataset['Platform'].isin(target_platforms)]

video_games_dataset = video_games_dataset.dropna()

X = video_games_dataset[['NA_Sales','EU_Sales','JP_Sales']].to_numpy()
y = video_games_dataset['Platform'].to_numpy().reshape((-1, ))

class_labels = video_games_dataset['Platform']


# print(y.value_counts())

print(y)
print("this is my X ")
print(X)

# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
#
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y,
# )

X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y,test_size=0.10,
                                                                           shuffle=True,
                                                                           stratify=y,
                                                                           )

print("this is the x train")
print(X_train)
print("i am targeting these platforms first")
print(y_train)

k_fold_helper = sklearn.model_selection.StratifiedKFold(n_splits=10,shuffle=True)
fold = 0
y_test_all = None
y_pred_all = None
for train_indices, test_indices in k_fold_helper.split(X,y):
    print(f'\n*** fold {fold}', "*" * 40)
    # printing the train/test indices for debugging purposes only
    # print('train indices',train_indices)
    # print('test indices', test_indices)

    # we will now use these indices to slice the corresponding rows for training
    X_train = X[train_indices]
    y_train = y[train_indices]
    # we will use these for testing purposes only
    X_test = X[test_indices]
    y_test = y[test_indices]

    #lets now start our machine learning model here
    machine_learning_model = sklearn.svm.SVC()

    # train/"fit" the model using the training set
    # here, we're giving it both X_train and y train,
    # that is, the feature

    machine_learning_model.fit(X_train, y_train)

    # now, use the fitted/trained model to predict the class/target for new, unseen data,
    # which for us, is the 15 rows we held out as the test set
    # the return value/result is the predicted y classes
    y_pred = machine_learning_model.predict(X_test)

    # compare the predictions to the actual, correct true answers

    print("true:", y_test)
    print(list(y_test))
    print("predicted:", y_pred)
    print(y_pred)

    model = sklearn.svm.SVC()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("y prediction")
    print(y_pred)

    accuracy = sklearn.metrics.accuracy_score(y_test, y_pred)
    print(f'accuracy: {accuracy:.3}')

    balance_accuracy = sklearn.metrics.balanced_accuracy_score(y_test,y_pred)
    print(f'balanced accuracy: {balance_accuracy:.3}')

    matrix = sklearn.metrics.confusion_matrix(y_test,y_pred,normalize='true')
    print()
    print("confusion matrix:")
    print(matrix)

    if y_test_all is None:
        y_test_all = np.copy(y_test)
        y_pred_all = np.copy(y_pred)
    else:
        y_test_all = np.hstack((y_test_all, y_test))
        y_pred_all = np.hstack((y_pred_all, y_pred))

    fold += 1

print(f'\n*** all folds', "*" * 40)
print('true:', y_test_all)
print("pred:",y_pred_all)
accuracy = sklearn.metrics.accuracy_score(y_test_all, y_pred_all)
print(f'accuracy: {accuracy:.3}')

# regular accuracy is great if the classes are balanced
# e.g., waht if we have 97 "0" and 3 "1" that would be imbalanced!
# so, use balanced accuract instead (or in addition)
balanced_accuracy = sklearn.metrics.balanced_accuracy_score(y_test_all, y_pred_all)
print(f'accuracy: {accuracy:.3}')

# computer a confusions matrix of the predictions
#                               (true                           ,pred)
cm = sklearn.metrics.confusion_matrix(y_test_all, y_pred_all, normalize='true')
# rows true cols predicted
print('confusion matrix:')
print(cm)



# i want my matrix to be blue and lets no make a confusions matrix
sklearn.metrics.ConfusionMatrixDisplay.from_predictions(y_test_all,y_pred_all, cmap='Blues',display_labels=target_platforms)
plt.title("platforms predicted by sales matrix")
plt.show()





# figure 1: scatter plot displaying NA Sales vs EU Sales
colors = ['blue','green','orange','pink','black']
platforms_by_color = dict(zip(target_platforms, colors))
row_colors = [platforms_by_color[i]for i in target_platforms]
print(row_colors)


plt.figure()

# for each platforms in the target platforms
# set the platforms corresponding to NA Sales and EU Sales
# then make a scatter for with  legendary color key
for platforms in target_platforms:
    vg_platforms_in_target_data = video_games_dataset[video_games_dataset['Platform']==platforms]
    NA_Sales = vg_platforms_in_target_data['NA_Sales']
    EU_Sales = vg_platforms_in_target_data['EU_Sales']
    color = platforms_by_color[platforms]
    plt.scatter(NA_Sales, EU_Sales, c=color, alpha=0.5, label=platforms)

plt.title("NA Sales vs EU Sales")
plt.xlabel("NA Sales")
plt.ylabel("EU Sales")
plt.legend(title="Platform")

plt.show()



# genre_subsets = video_games_dataset.groupby('')
video_games_dataset['Genre'].value_counts().plot(kind='bar')

# plt.bar(x=xArg + 0.35, height=JP_Sales, width=0.35, label='JP_Sales',color='blue')
# plt.xticks(xArg + 0.35 / 2,genres)

plt.figure()
# global_sales_data = video_games_dataset['Global_sales']
plt.title("global sales by platform")
global_sales_by_platform = video_games_dataset.boxplot(column='Global_Sales', by='Platform')
plt.ylabel("Global sales (million)s")
plt.tight_layout()
plt.show()


# Now lets get interesting statistics like mean, median, min, etc

# first lets compute the game with the max sales for each
game_sale_modified = video_games_dataset.groupby('Name')['Global_Sales'].sum().reset_index()
game_max_sales = game_sale_modified.loc[game_sale_modified['Global_Sales'].idxmax()]
game_name_max = game_max_sales['Name']
max_sales = game_max_sales['Global_Sales']
print("the game with max sales is ",game_name_max)
print("the max sales is ",max_sales)
print()

# now get the min sales
game_min_sales = game_sale_modified.loc[game_sale_modified['Global_Sales'].idxmin()]
game_name_min = game_min_sales['Name']
min_sales = game_min_sales['Global_Sales']
print("the game with max sales is ",game_name_min)
print("the max sales is ",min_sales)
print()

#average sales globally
global_average_sales = game_sale_modified['Global_Sales'].mean()
print("this is the average sales globally: ",global_average_sales)

# compare ps3 total sales vs xbox 360 total sales
ps3_total_sales = video_games_dataset[video_games_dataset['Platform'] == 'PS3']['Global_Sales'].sum()
print("this is ps3 total sales", ps3_total_sales)

x360_total_sales = video_games_dataset[video_games_dataset['Platform'] == 'X360']['Global_Sales'].sum()
print("this is xbox 360 total sales", x360_total_sales)




