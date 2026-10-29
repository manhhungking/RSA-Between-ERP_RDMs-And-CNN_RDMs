% Descriptive audit figure: mean participant/layer/condition RSA over time
% with the canonical EEG z-score and the raw-ERP sensitivity analysis.
% This is saved separately and makes no inferential claim.
clear; clc;
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
out=fullfile(repo,'RSA_Outputs','Integrity_Audit','Full_Rebuild');
models={'AlexNet-Places365','AlexNet-ImageNet', ...
    'ResNet18-Places365','ResNet18-ImageNet', ...
    'ResNet50-Places365','ResNet50-ImageNet'};
profiles=nan(6,2,175);
for m=1:6
    slug=lower(strrep(models{m},'-','_'));
    S=load(fullfile(out,['normalization_and_by_fdr_' slug '.mat']), ...
        'mu_z','mu_raw');
    profiles(m,1,:)=squeeze(mean(S.mu_z,[1 2]));
    profiles(m,2,:)=squeeze(mean(S.mu_raw,[1 2]));
end
limit=1.08*max(abs(profiles),[],'all');
fig=figure('Visible','off','Color','w','Units','pixels', ...
    'Position',[80 80 1500 820]);
t=tiledlayout(fig,2,3,'TileSpacing','compact','Padding','compact');
for m=1:6
    slug=lower(strrep(models{m},'-','_'));
    S=load(fullfile(out,['normalization_and_by_fdr_' slug '.mat']), ...
        'time_points');
    times=double(S.time_points(:)');
    z=squeeze(profiles(m,1,:));
    raw=squeeze(profiles(m,2,:));
    ax=nexttile(t,m);hold(ax,'on');
    h1=plot(ax,times,z,'-','Color',[0.04 0.28 0.68],'LineWidth',2.2);
    h2=plot(ax,times,raw,'--','Color',[0.77 0.28 0.08],'LineWidth',2.2);
    xline(ax,0,':','Color',[0.35 0.35 0.35], ...
        'LineWidth',1.1,'HandleVisibility','off');
    yline(ax,0,'-','Color',[0.65 0.65 0.65], ...
        'LineWidth',0.8,'HandleVisibility','off');
    xlim(ax,[-100 596]);ylim(ax,[-limit limit]);
    title(ax,strrep(models{m},'-',' – '),'FontSize',15,'FontWeight','bold');
    xlabel(ax,'Time (ms)','FontSize',13);
    ylabel(ax,'Mean RSA (\rho)','FontSize',13);
    set(ax,'FontName','Arial','FontSize',12,'LineWidth',1.1,'Box','off');
    if m==1
        legend(ax,[h1 h2],{'EEG z-score','Raw ERP'}, ...
            'Location','northwest','FontSize',10,'Box','off');
    end
end
exportgraphics(fig,fullfile(out,'normalization_sensitivity_timecourses.pdf'), ...
    'ContentType','vector');
exportgraphics(fig,fullfile(out,'normalization_sensitivity_timecourses.png'), ...
    'Resolution',300);
close(fig);
