
How to run

Make sure you are in the code folder with the main file.
to run the porgram normally enter this in the terminal:
  python main.py
If you want to change the seed run
  python main.py --seed desired_seed


Where to Find the Output
All results are saved in a new, timestamped folder inside the output directory. For example, a new run might create a folder like this:

output/run_20250904-155310/

Inside this folder, you will find:

pipelines.txt: A text file containing the best enhancement pipelines found by the optimizers.

test_results.csv: A spreadsheet with detailed quality scores (SSIM, PSNR) for each image in your test set, comparing the original distorted image to the newly enhanced version.

test_images/: A folder containing the final, enhanced versions of your test images.

The all tests folder contain the tests that rae refernced in the report.