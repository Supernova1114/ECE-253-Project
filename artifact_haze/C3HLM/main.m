% Batch runner for C3HLM (Wang et al., TGRS 2024), adapted for MATLAB Online.
% Changes from the original main.m:
%   - reads every image under images/ and writes results to results/, both next to this main.m
%     (subfolders are searched and mirrored, e.g. images/custom_dataset/x.jpg -> results/custom_dataset/x.png)
%   - Linux/portable paths (fullfile) instead of 'image\11_Images\'
%   - accepts bmp/png/jpg/jpeg/tif inputs (any letter case), not only bmp
%   - writes each result as PNG instead of displaying it and pausing
%   - skips non-RGB images with a warning; prints progress and timing
%   - optionally downscales large images (max_size) so WLS / superpixels fit in memory, then (keep_size)
%     resizes the result back to the original resolution so it matches the input and its annotations
% The algorithm itself (CCCBLSHL.m and helpers) is unchanged.
%
% Expected layout (top level of the MATLAB Drive workspace):
%   main.m, CCCBLSHL.m, estimate_airlight.m, wls_optimization.m, Grayscale_remapping.m
%   images/    <- input images (may contain subfolders)
%   results/   <- created automatically

clear; close all

% ---- Settings ----------------------------------------------------------
root_dir = fileparts(mfilename('fullpath'));     % folder containing this main.m
if isempty(root_dir), root_dir = pwd; end        % (e.g. when run as a selection)
input_dir    = fullfile(root_dir, 'images');     % folder of input images
output_dir   = fullfile(root_dir, 'results');    % created if missing
show_figures = false;                            % true = also show input/output side by side
max_size     = 2048;                             % longest side in pixels; larger images are downscaled (0 = off)
keep_size    = true;                             % true = resize the result back to the input's original size
% ------------------------------------------------------------------------

if ~isfolder(input_dir)
    error('Input folder not found: %s\nCreate an images/ folder next to main.m and upload your images into it.', input_dir);
end
if ~isfolder(output_dir)
    mkdir(output_dir);
end

% All image files under images/, including subfolders (extension check is case-insensitive)
exts = {'.bmp', '.png', '.jpg', '.jpeg', '.tif', '.tiff'};
listing = dir(fullfile(input_dir, '**', '*'));
listing = listing(~[listing.isdir]);
[~, ~, file_exts] = cellfun(@fileparts, {listing.name}, 'UniformOutput', false);
listing = listing(ismember(lower(file_exts), exts));
if isempty(listing)
    error('No images found in %s', input_dir);
end

fprintf('Processing %d images from %s -> %s\n', numel(listing), input_dir, output_dir);
t_all = tic;

for i_img = 1:numel(listing)
    in_path = fullfile(listing(i_img).folder, listing(i_img).name);
    rel_dir = erase(listing(i_img).folder, input_dir);   % subfolder relative to images/ ('' if none)
    rel_name = fullfile(rel_dir, listing(i_img).name);

    Input = imread(in_path);
    [~, img_name, ~] = fileparts(listing(i_img).name);
    img_name = strrep(img_name, '_input', '');

    if size(Input, 3) ~= 3
        warning('Skipping %s: not a 3-channel RGB image', rel_name);
        continue
    end

    % Downscale large images (e.g. 20 MP photos): the WLS solve (A\b) has one unknown per pixel
    % and runs out of memory at full resolution. Same limit as USUIR eval.py --max_size.
    orig_size = size(Input, 1:2);
    if max_size > 0 && max(size(Input, 1:2)) > max_size
        old_size = size(Input, 1:2);
        Input = imresize(Input, max_size / max(old_size));
        fprintf('  resized %dx%d -> %dx%d\n', old_size(2), old_size(1), size(Input, 2), size(Input, 1));
    end

    t_img = tic;
    output = CCCBLSHL(Input);  % Constrained Color Compensation + Background Light Color Space-based Haze-Line Model

    % Keep values in a valid image range before saving; mirror the input subfolder under results/
    output = min(max(real(output), 0), 1);
    % Upscale back to the original resolution so annotations made on the original images still line up
    if keep_size && ~isequal(size(output, 1:2), orig_size)
        output = imresize(output, orig_size, 'bicubic');
        output = min(max(output, 0), 1);
        fprintf('  output resized back to %dx%d\n', orig_size(2), orig_size(1));
    end
    out_dir = fullfile(output_dir, rel_dir);
    if ~isfolder(out_dir)
        mkdir(out_dir);
    end
    imwrite(output, fullfile(out_dir, [img_name '.png']));
    fprintf('[%d/%d] %s  (%.1f s)\n', i_img, numel(listing), rel_name, toc(t_img));

    if show_figures
        figure(1);
        subplot(1, 2, 1); imshow(Input);  title('Original Image');
        subplot(1, 2, 2); imshow(output); title('Enhanced Image');
        drawnow;
    end
end

fprintf('Done in %.1f s\n', toc(t_all));
