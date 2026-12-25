clear;
clc;
load('Wbar45-60-75-NWTL.mat')

% Columns of x: W_bar = 45, 60, 75, followed by NWTL (theta = 75).
Data = {x(:,1), x(:,2), x(:,3), x(:,4)};
Colors = {[0.24,0.55,0.72],...
          [0.24,0.55,0.72],...
          [0.24,0.55,0.72],...
          [1,0.75,0.39]};

Names = {'WTL_45_stem','WTL_60_stem',...
         'WTL_75_stem','NWTL_stem'};
for i = 1:4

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

    % Page size (adjustable)
    width  = 6.5;
    height = 4;

    set(gcf,'PaperSize',[width height]);
    set(gcf,'PaperPosition',[0 0 width height]);
    set(gcf,'PaperPositionMode','manual');

    print(gcf,Names{i},'-dpdf','-painters');

end
