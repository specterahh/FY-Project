# Sources considered but not downloaded

These were looked at and then skipped, so the collector would not wait on
approvals or break site terms.

- **NTU RGB+D / NTU RGB+D 120**: standard skeleton action dataset, but
  access requires a signed academic request. Skipped.
- **YouTube**: the user asked for a crawler, but YouTube scraping is not
  allowed here. The Figshare Evacuation Videos Database already redistributes
  some real-world evacuations under CC BY 4.0; those official files were used
  instead of going back to YouTube.
- **CUHK Avenue / ShanghaiTech Campus / PETS 2009**: commonly used anomaly
  datasets, but current download pages are registration-gated or unstable.
  Not waited on.
- **Jülich Pedestrian Dynamics Data Archive (corridor5, evacuation_narrow_door)**:
  excellent corridor and evacuation-drill material for research citation, but
  the public pages do not expose a simple anonymous file URL in the collector
  run, and some items may require accepting archive terms in a browser.
  Not forced.
- **Pixabay API / remaining Pexels search scrape**: an API key was not
  available. Only a short curated list of official Pexels per-video download
  URLs was used, plus hallway footage already in the fire/smoke thesis folder.
- **UCF-Crime / large third-party mirrors**: skipped when a login or unclear
  license stood in the way.

The UMN unusual-crowd set plus indoor Figshare evacuations, Pexels hallway
clips, existing thesis hallway footage, and any Commons videos are the
working corpus.
