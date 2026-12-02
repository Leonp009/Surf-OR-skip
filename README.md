# Surf or Skip · Koksijde

A machine learning project (Vlerick Business School, Machine Learning course) that predicts surf and kite conditions in Koksijde, Belgium.

- **Surf:** a LightGBM model corrects the wave forecast, trained on real wave measurements (Trapegeer buoy).
- **Kite:** two LightGBM models correct the wind and gust forecast, trained on real wind measurements (Nieuwpoort).
- **App:** GitHub Actions runs `build.py` twice a day with the newest forecast and publishes the result with GitHub Pages.

## Data and credits
- Weather and wave forecasts: [Open-Meteo.com](https://open-meteo.com/), licensed under CC BY 4.0.
- Models trained with measurements of the Meetnet Vlaamse Banken (Vlaamse Hydrografie, Agentschap MDK).
  The raw measurements are not included in this repository.

Non-commercial student project. The advice is a rule of thumb: always check the conditions and local rules yourself.
