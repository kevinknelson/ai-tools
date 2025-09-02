import os
from app.modules.chat.ui import UiBuild

if __name__ == "__main__":
    app = UiBuild().render()
    app.launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7860")))
