import os
import requests
from datetime import datetime
from dotenv import load_dotenv


load_dotenv()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")


def _simplify_forecast_item(item: dict) -> dict:
    """Chuyển 1 mục forecast (3h) thành dict đơn giản, bao gồm điều kiện thời tiết."""
    weather = item.get("weather", [{}])[0]
    return {
        "temp": item["main"]["temp"],
        "humidity": item["main"]["humidity"],
        "rain": item.get("rain", {}).get("3h", 0.0),
        "wind_speed": item["wind"]["speed"],
        "clouds": item["clouds"]["all"],
      
        "condition": weather.get("main", "Unknown"),
        
        "description": weather.get("description", "")
    }


def get_weather_forecast(request: str) -> dict:
    city, mode = request.split(", ")
    print(f"\033[91mFetching weather data for {city} in mode '{mode}'...\033[0m")

    if not OPENWEATHER_API_KEY:
        raise RuntimeError("OpenWeather API key is missing. Please set it in the .env file.")

    # 1) Geocode: lấy lat/lon
    geo_resp = requests.get("http://api.openweathermap.org/data/2.5/weather", params={
        "q": city,
        "appid": OPENWEATHER_API_KEY
    })
    geo_resp.raise_for_status()
    coord = geo_resp.json().get("coord", {})
    lat, lon = coord.get("lat"), coord.get("lon")

    if mode == "current":
        # Lấy dữ liệu thời tiết hiện tại
        url = "http://api.openweathermap.org/data/2.5/weather"
        params = {
            "lat": lat, "lon": lon,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric", "lang": "en"
        }
        resp = requests.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

        weather = data.get("weather", [{}])[0]
        return {
            "temp": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "rain": data.get("rain", {}).get("1h", 0.0),
            "wind_speed": data["wind"]["speed"],
            "clouds": data["clouds"]["all"],
            "condition": weather.get("main", "Unknown"),
            "description": weather.get("description", "")
        }

    elif mode == "weekly":
    
        url = "http://api.openweathermap.org/data/2.5/forecast"
        params = {
            "lat": lat, "lon": lon,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric", "lang": "en"
        }
        resp = requests.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

        daily_map = {}
        for item in data.get("list", []):
            dt = datetime.strptime(item["dt_txt"], "%Y-%m-%d %H:%M:%S")
            date = dt.date()
           
            if date == datetime.utcnow().date():
                continue

           
            if date not in daily_map or dt.hour == 12:
                daily_map[date] = item

       
        next_5 = sorted(daily_map.items())[:5]
        return [_simplify_forecast_item(item) for _, item in next_5]

    else:
        raise ValueError("Invalid mode. Choose 'current' or 'weekly'.")


if __name__ == "__main__":
    today = get_weather_forecast("Hanoi, current")
    print("Today simplified:", today)

    week = get_weather_forecast("Hanoi, weekly")
    print("5-day simplified:")
    for day in week:
        print(day)
