PREFIX ?= /usr/local
APPDIR := $(CURDIR)

.PHONY: install uninstall test doctor

install:
	@echo "Installing Hydrogen2026 from $(APPDIR) to $(PREFIX)/bin..."
	@install -d $(DESTDIR)$(PREFIX)/bin
	@printf '#!/bin/bash\ncd %s && exec python3 main.py "$$@"\n' '$(APPDIR)' \
		> $(DESTDIR)$(PREFIX)/bin/hydrogen
	@chmod +x $(DESTDIR)$(PREFIX)/bin/hydrogen
	@install -d $(DESTDIR)/usr/share/applications
	@install -m 644 hydrogen2026.desktop $(DESTDIR)/usr/share/applications/
	@update-desktop-database $(DESTDIR)/usr/share/applications/ 2>/dev/null || true
	@echo "Installed. Launch via Rofi or run 'hydrogen'."

uninstall:
	@echo "Uninstalling Hydrogen2026..."
	@rm -f $(DESTDIR)$(PREFIX)/bin/hydrogen
	@rm -f $(DESTDIR)/usr/share/applications/hydrogen2026.desktop
	@update-desktop-database $(DESTDIR)/usr/share/applications/ 2>/dev/null || true
	@echo "Uninstalled."

test:
	@python3 test_regressions.py

# Check every generated world for problems that would stop it loading.
doctor:
	@python3 worldcheck.py $(WORLD)
