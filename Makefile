.PHONY: install uninstall

install:
	@echo "Installing Hydrogen2026 to /usr/local/bin..."
	@echo '#!/bin/bash' > /usr/local/bin/hydrogen
	@echo 'cd /home/kami/Hydrogen2026 && python3 main.py "$$@"' >> /usr/local/bin/hydrogen
	@chmod +x /usr/local/bin/hydrogen
	@cp hydrogen2026.desktop /usr/share/applications/
	@update-desktop-database /usr/share/applications/ || true
	@echo "Installed successfully! You can now launch it via Rofi or type 'hydrogen'."

uninstall:
	@echo "Uninstalling Hydrogen2026..."
	@rm -f /usr/local/bin/hydrogen
	@rm -f /usr/share/applications/hydrogen2026.desktop
	@update-desktop-database /usr/share/applications/ || true
	@echo "Uninstalled successfully."
