import os
from dotenv import load_dotenv
load_dotenv(override=True)

from app.modules.tooled_chat.streamlit_ui import UiBuild

if __name__ == "__main__":
    app = UiBuild().render()
