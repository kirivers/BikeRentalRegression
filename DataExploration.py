import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
bike_rental_df = pd.read_csv('./Data/bike_rental.csv')

# Compare Holiday and non-Holiday weekends
fig, ax = plt.subplots()

means = (
    bike_rental_df.loc[bike_rental_df["holiday"] == "Yes"].mean(numeric_only=True)['count'],
    bike_rental_df.loc[bike_rental_df["holiday"] == "No"].mean(numeric_only=True)['count']
)

bars = ('Yes', 'No')
bar_labels = ('Holiday', 'Non-Holiday')

ax.bar(bars, means, tick_label = bar_labels, color=['indianred', 'rebeccapurple'])
ax.set_ylabel('Average Rental Count')

# Plot month, season, working day, and weather to view trends

sort_months = {
    'January' : 1,
    'February' : 2,
    'March' : 3,
    'April' : 4,
    'May' : 5,
    'June' : 6,
    'July' : 7,
    'August': 8,
    'September' : 9,
    'October' : 10,
    'November' : 11,
    'December' : 12
}

bike_rental_df['month_num'] = bike_rental_df['month'].apply(lambda x: sort_months[x])

month = pd.DataFrame(bike_rental_df.groupby('month_num').mean(numeric_only=True)['count'])
season = pd.DataFrame(bike_rental_df.groupby('season').mean(numeric_only=True)['count'])
working_day = pd.DataFrame(bike_rental_df.groupby('working_day').mean(numeric_only=True)['count'])
weather = pd.DataFrame(bike_rental_df.groupby('weather').mean(numeric_only=True)['count'])

# Months are unsorted, seasons are unsorted
month.plot(kind='bar')
season.plot(kind='bar')
working_day.plot(kind='bar')
weather.plot(kind='bar')

# Compare numbers of casual versus registered bikers over the months. 

casual = bike_rental_df.groupby('month_num').mean(numeric_only=True)['casual']
registered = bike_rental_df.groupby('month_num').mean(numeric_only=True)['registered']


df = pd.concat([casual, registered], axis=1)

plt.bar(
    ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],
    df['registered'],
    color = 'indianred',
    label = 'registered'
)
plt.bar(
    ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],
    df['casual'],
    bottom = df['registered'],
    color = 'wheat',
    label = 'casual'
)
plt.legend(loc="upper left")
plt.ylabel('Average Rental Count')


# Plot Temperature, Feels Like, Humidity, and Windspeed against counts of rentals. 

fig, axs = plt.subplots(4, 1, sharex=True, layout='constrained')

axs[0].scatter(bike_rental_df['count'], bike_rental_df['temp'], c='indianred', marker = '.')
axs[0].set_ylabel("Temperature")
axs[1].scatter(bike_rental_df['count'], bike_rental_df['feels_temp'], c='tomato', marker = '.')
axs[1].set_ylabel("\"Feels\"")
axs[2].scatter(bike_rental_df['count'], bike_rental_df['humidity'], c='cornflowerblue', marker = '.')
axs[2].set_ylabel("Humidity")
axs[3].scatter(bike_rental_df['count'], bike_rental_df['windspeed'], c='silver', marker = '.')
axs[3].set_ylabel("Windspeed")
axs[3].set_xlabel("Count")

