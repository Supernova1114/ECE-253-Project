% Batch runner for C3HLM (Wang et al., TGRS 2024), adapted for MATLAB Online.
% Changes from the original main.m:
%   - Linux/portable paths (fullfile) instead of 'image\11_Images\'
%   - accepts bmp/png/jpg/jpeg/tif inputs, not only bmp
%   - writes each result to output_dir as PNG instead of displaying it and pausing
%   - skips non-RGB images with a warning; prints progress and timing
%   - optionally downscales large images (max_size) so WLS / superpixels fit in memory
% The algorithm itself (CCCBLSHL.m and helpers) is unchanged.

clear; close all

% ---- Settings ----------------------------------------------------------
input_dir    = fullfile('image', '11_Images');   % folder of input images
output_dir   = 'results';                        % created if missing
show_figures = false;                            % true = also show input/output side by side
max_size     = 2048;                             % longest side in pixels; larger images are downscaled (0 = off)
% ------------------------------------------------------------------------

if ~isfolder(input_dir)
    error('Input folder not found: %s (current folder: %s)', input_dir, pwd);
end
if ~isfolder(output_dir)
    mkdir(output_dir);
end

exts = {'*.bmp', '*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff'};
listing = [];
for k = 1:numel(exts)
    listing = [listing; dir(fullfile(input_dir, exts{k}))]; %#ok<AGROW>
end
if isempty(listing)
    error('No images found in %s', input_dir);
end

fprintf('Processing %d images from %s -> %s\n', numel(listing), input_dir, output_dir);
t_all = tic;

for i_img = 1:numel(listing)
    Input = imread(fullfile(listing(i_img).folder, listing(i_img).name));
    [~, img_name, ~] = fileparts(listing(i_img).name);
    img_name = strrep(img_name, '_input', '');

    if size(Input, 3) ~= 3
        warning('Skipping %s: not a 3-channel RGB image', listing(i_img).name);
        continue
    end

    % Downscale large images (e.g. 20 MP photos): the WLS solve (A\b) has one unknown per pixel
    % and runs out of memory at full resolution. Same limit as USUIR eval.py --max_size.
    if max_size > 0 && max(size(Input, 1:2)) > max_size
        old_size = size(Input, 1:2);
        Input = imresize(Input, max_size / max(old_size));
        fprintf('  resized %dx%d -> %dx%d\n', old_size(2), old_size(1), size(Input, 2), size(Input, 1));
    end

    t_img = tic;
    output = CCCBLSHL(Input);  % Constrained Color Compensation + Background Light Color Space-based Haze-Line Model

    % Keep values in a valid image range before saving
    output = min(max(real(output), 0), 1);
    imwrite(output, fullfile(output_dir, [img_name '.png']));
    fprintf('[%d/%d] %s  (%.1f s)\n', i_img, numel(listing), listing(i_img).name, toc(t_img));

    if show_figures
        figure(1);
        subplot(1, 2, 1); imshow(Input);  title('Original Image');
        subplot(1, 2, 2); imshow(output); title('Enhanced Image');
        drawnow;
    end
end

fprintf('Done in %.1f s\n', toc(t_all));
