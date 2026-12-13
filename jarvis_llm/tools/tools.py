"""Legacy tool helpers.

The assistant's tools now live in :mod:`jarvis_tools.builtin` and are executed
through the tool engine. This module keeps the original function names
importable and hosts the Selenium automation used by ``play_song`` when an
automation browser is configured. Selenium is imported lazily: it is only
needed for that one path and used to be loaded (with a hard-coded personal
browser profile) on every start-up.
"""

from typing import Optional


def get_user_info(user_id, special="none"):
    return f"User {user_id} details retrieved (special: {special})"


def get_weather_report(city, date="today"):
    from jarvis_tools.builtin import get_weather_report as _impl

    return _impl(city, date)


def play_first_youtube_result(search_url: str, browser_path: str, user_data_dir: Optional[str] = None) -> None:
    """Open ``search_url`` in a Chromium-based browser and click the first video."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait

    options = Options()
    options.binary_location = browser_path
    options.add_argument("--start-maximized")
    if user_data_dir:
        options.add_argument(f"--user-data-dir={user_data_dir}")
        options.add_argument("--profile-directory=Default")
    options.add_experimental_option("detach", True)
    options.add_argument("--disable-logging")

    driver = webdriver.Chrome(options=options)
    driver.execute_script("window.open('');")
    driver.switch_to.window(driver.window_handles[-1])
    driver.get(search_url)

    wait = WebDriverWait(driver, 15)
    wait.until(EC.visibility_of_element_located((By.ID, "contents")))
    first_video = wait.until(
        EC.element_to_be_clickable((By.CSS_SELECTOR, "#contents ytd-video-renderer #video-title"))
    )
    first_video.click()


def play_song(song_name):
    from jarvis_tools.builtin import play_song as _impl

    return _impl(song_name)


if __name__ == "__main__":
    print(play_song("Sicko Mode"))
