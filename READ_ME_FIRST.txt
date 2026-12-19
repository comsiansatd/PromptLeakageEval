HOW TO UPLOAD THIS PACKAGE TO A NEW GITHUB REPOSITORY

The old name has been removed from every file, and the code folder is now called promptleak, so almost every file
has changed. Uploading into a new, empty repository is simpler than updating the old one.

1. On GitHub, click + (top right) > New repository. Repository name: PromptLeakageEval. Choose Public.
   Do NOT tick "Add a README file". Click Create repository.
2. On the new, empty repository page, click the link "uploading an existing file".
3. Upload the batches below one at a time. For each batch: open the batch folder on your computer, select
   everything INSIDE it (Ctrl+A), drag it onto the GitHub upload page, wait until all files are listed,
   then click Commit changes. Then click Add file > Upload files on the repository's main page for the next batch.
   Always upload on the repository's MAIN page, so the folders land in the right place.

b1: 95 files. Open this folder, select everything inside it (.gitignore, AUTHORS, CITATION.cff, Dockerfile, LICENSE, Makefile, README.md, RESULTS.md, VERIFICATION.md, data, experiments, outputs, pyproject.toml, requirements-lock.txt, requirements-real.txt, requirements.txt), and drag it onto the upload page.
b2: 95 files. Open this folder, select everything inside it (outputs), and drag it onto the upload page.
b3: 95 files. Open this folder, select everything inside it (outputs), and drag it onto the upload page.
b4: 95 files. Open this folder, select everything inside it (outputs, paper, promptleak), and drag it onto the upload page.
b5: 19 files. Open this folder, select everything inside it (promptleak, tee_emulator, tests), and drag it onto the upload page.

The corpus is included compressed (data/promptbench_leak.jsonl.gz, 2.4 MB), so every file fits the web upload.

4. When everything is uploaded, open the old repository (SecuPrompt) > Settings > scroll to the bottom > Archive or
   Delete this repository. Deleting cannot be undone, so download a copy first (Code > Download ZIP) if you want one.
