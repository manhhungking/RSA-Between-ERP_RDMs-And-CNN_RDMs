function Plot_BA_Canonical()
% Publication-quality descriptive figures for the isolated BA audit.
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
canon=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026');
out=fullfile(repo,'RSA_Outputs','BA_Explanatory_Audit_Canonical_Eye0p80');
figdir=fullfile(out,'Figures');tabdir=fullfile(out,'Tables');if ~isfolder(figdir),mkdir(figdir);end
A=load(fullfile(canon,'cache','canonical_eye0p80_all142_rsa.mat'));
models={'AlexNet','AlexNet','ResNet18','ResNet18','ResNet50','ResNet50'};
pre={'Places365','ImageNet','Places365','ImageNet','Places365','ImageNet'};
labels=string(models)+"-"+string(pre);conds={'GA','BA','GD','BD'};
colors=[0 .45 .74;.85 .15 .15;.2 .65 .45;.55 .35 .75];times=-100:4:596;

%% Six condition time courses with participant confidence bands.
f=figure('Visible','off','Color','w','Position',[30 30 1800 1050]);tl=tiledlayout(2,3,'Padding','compact','TileSpacing','compact');
for m=1:6
    ax=nexttile(tl);hold(ax,'on');X=A.all_RSA(:,A.modelIndices{m},:,:);pt=squeeze(mean(X,2));
    lineHandles=gobjects(1,4);
    for c=1:4
        y=squeeze(mean(pt(:,c,:),1))';e=tinv(.975,33)*squeeze(std(pt(:,c,:),0,1))'/sqrt(34);
        fill(ax,[times fliplr(times)],[y-e fliplr(y+e)],colors(c,:),'FaceAlpha',.10,'EdgeColor','none');
        lw=1.7;if c==2,lw=2.8;end;lineHandles(c)=plot(ax,times,y,'Color',colors(c,:),'LineWidth',lw);
    end
    xline(ax,0,'--k','LineWidth',1);yline(ax,0,'-','Color',[.5 .5 .5]);title(ax,labels(m),'FontWeight','bold');
    xlabel(ax,'Time (ms)');ylabel(ax,'RSA (\rho)');xlim(ax,[-100 596]);set(ax,'FontSize',11,'LineWidth',1,'Box','on');
    if m==6,legend(ax,lineHandles,conds,'Location','southeast','Orientation','horizontal');end
end
title(tl,'Condition time courses across CNN layers (mean ± 95% participant CI)','FontSize',16,'FontWeight','bold');
exportgraphics(f,fullfile(figdir,'BA_condition_temporal_profiles.pdf'),'ContentType','vector');
exportgraphics(f,fullfile(figdir,'BA_condition_temporal_profiles.png'),'Resolution',300);close(f);

%% Participant-level early ROI distributions.
early=times>=80&times<=200;f=figure('Visible','off','Color','w','Position',[30 30 1800 1050]);tl=tiledlayout(2,3,'Padding','compact','TileSpacing','compact');
for m=1:6
    ax=nexttile(tl);hold(ax,'on');V=squeeze(mean(A.all_RSA(:,A.modelIndices{m},:,early),[2 4]));
    for c=1:4
        x=c+linspace(-.14,.14,34)';scatter(ax,x,V(:,c),17,colors(c,:),'filled','MarkerFaceAlpha',.35);
        mu=mean(V(:,c));ci=tinv(.975,33)*std(V(:,c))/sqrt(34);errorbar(ax,c,mu,ci,'Color',colors(c,:),'LineWidth',2.5,'CapSize',11);
    end
    xticks(ax,1:4);xticklabels(ax,conds);yline(ax,0,'-','Color',[.5 .5 .5]);title(ax,labels(m),'FontWeight','bold');
    ylabel(ax,'80–200 ms RSA (\rho)');set(ax,'FontSize',11,'LineWidth',1,'Box','on');
end
title(tl,'Participant-level early RSA (points; mean ± 95% CI)','FontSize',16,'FontWeight','bold');
exportgraphics(f,fullfile(figdir,'BA_participant_early_RSA.pdf'),'ContentType','vector');
exportgraphics(f,fullfile(figdir,'BA_participant_early_RSA.png'),'Resolution',300);close(f);

%% Components contributing to the descriptive mask difference.
M=readtable(fullfile(tabdir,'cluster_mechanism_summary.csv'),'TextType','string');
G=readtable(fullfile(tabdir,'participant_specific_CNN_geometry.csv'),'TextType','string');
metrics={'EarlyMeanRho','MeanParticipantSD','EarlyClusterFormingProportion','SignificantClusterCoverage','MeanValidStimuli'};
ylabs={'Early mean RSA','Participant SD','Cluster-forming cell proportion','Significant-cluster coverage','Valid stimuli'};
f=figure('Visible','off','Color','w','Position',[30 30 1850 1050]);tl=tiledlayout(2,3,'Padding','compact','TileSpacing','compact');
for z=1:5
    ax=nexttile(tl);V=zeros(6,4);
    for m=1:6
        for c=1:4
            row=M.Model==models{m}&M.Pretraining==pre{m}&M.Condition==condition_name(c);V(m,c)=M.(metrics{z})(row);
        end
    end
    b=bar(ax,V,'grouped');for c=1:4,b(c).FaceColor=colors(c,:);end;xticks(ax,1:6);xticklabels(ax,labels);xtickangle(ax,25);
    ylabel(ax,ylabs{z});set(ax,'FontSize',10,'LineWidth',1,'Box','on');
end
ax=nexttile(tl);V=zeros(6,4);
for m=1:6
    for c=1:4
        row=G.Model==models{m}&G.Pretraining==pre{m}&G.Condition==condition_name(c);V(m,c)=mean(G.CNNCategoryRSA(row));
    end
end
b=bar(ax,V,'grouped');for c=1:4,b(c).FaceColor=colors(c,:);end;xticks(ax,1:6);xticklabels(ax,labels);xtickangle(ax,25);
ylabel(ax,'CNN–category RSA');set(ax,'FontSize',10,'LineWidth',1,'Box','on');legend(ax,conds,'Location','northoutside','Orientation','horizontal');
title(tl,'Descriptive components of the BA pattern','FontSize',16,'FontWeight','bold');
exportgraphics(f,fullfile(figdir,'BA_mechanism_components.pdf'),'ContentType','vector');
exportgraphics(f,fullfile(figdir,'BA_mechanism_components.png'),'Resolution',300);close(f);
end

function s=condition_name(c)
n=["Good-attended","Bad-attended","Good-distracted","Bad-distracted"];s=n(c);
end
