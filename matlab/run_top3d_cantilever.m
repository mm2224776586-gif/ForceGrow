function run_top3d_cantilever()
%RUN_TOP3D_CANTILEVER Run the upstream cantilever and export its reference data.
repo = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(repo, 'results', 'top3d');
if ~isfolder(out)
    mkdir(out);
end
previousVisibility = get(groot, 'DefaultFigureVisible');
restore = onCleanup(@() set(groot, 'DefaultFigureVisible', previousVisibility)); %#ok<NASGU>
set(groot, 'DefaultFigureVisible', 'off');
window = figure('Color', 'w');
closeFigure = onCleanup(@() close(window)); %#ok<NASGU>
[xPhys, complianceHistory, finalCompliance] = top3d(60,20,4,0.3,3,1.5);
save(fullfile(out, 'final.mat'), 'xPhys', 'complianceHistory', 'finalCompliance', '-v7');
exportgraphics(gca, fullfile(out, 'top3d.png'), 'Resolution', 160);
fprintf('Top3d reference: %d steps, final compliance %.9f\n', numel(complianceHistory), finalCompliance);
end
