clear;
clc;
load('Wbar90-75-60.mat')

% Columns of x: W_bar = 90, 75, 60; theta = 90, 75, 45, 15 within each group.
Data = {x(:,1), x(:,2), x(:,3), x(:,4), ...
        x(:,5), x(:,6), x(:,7), x(:,8), ...
        x(:,9), x(:,10), x(:,11), x(:,12)};

Colors = repmat({[0.24,0.55,0.72]}, 1, 12);
Names = {'W90theta90_stem','W90theta75_stem','W90theta45_stem','W90theta15_stem',...
         'W75theta90_stem','W75theta75_stem','W75theta45_stem','W75theta15_stem',...
         'W60theta90_stem','W60theta75_stem','W60theta45_stem','W60theta15_stem'};

for i = 1:12
    figure('Color','w');

    stem(Data{i},...
        'Marker','p',...
        'LineWidth',2,...
        'Color',Colors{i});

    ylabel('x_k (min)');
    xlabel('k');

    ax = gca;
    ax.FontName = 'Times New Roman';
    ax.FontSize = 28;
    ax.YTick = [6 12 18 24];
    ax.YLim = [0 25];

    box on

    %% -------- PDF output --------
    set(gcf,'PaperUnits','inches');
    width  = 6;
    height = 3.5;
    set(gcf,'PaperSize',[width height]);
    set(gcf,'PaperPosition',[0 0 width height]);
    set(gcf,'PaperPositionMode','manual');

    print(gcf,Names{i},'-dpdf','-painters');
end
