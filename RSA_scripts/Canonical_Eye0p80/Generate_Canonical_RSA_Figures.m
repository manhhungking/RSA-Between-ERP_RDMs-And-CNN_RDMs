function Generate_Canonical_RSA_Figures(itemIndex)
% Export one canonical RSA figure per MATLAB process.
% itemIndex 1:6 = model/pretraining RSA; 7:9 = architecture delta RSA.
arguments, itemIndex (1,1) double {mustBeInteger,mustBeInRange(itemIndex,1,9)}, end
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
root=fullfile(repo,'RSA_Outputs','Canonical_Eye0p80_2026'); out=fullfile(root,'Figures');
models={'AlexNet','AlexNet','ResNet18','ResNet18','ResNet50','ResNet50'};
pre={'Places365','ImageNet','Places365','ImageNet','Places365','ImageNet'};
slugs={'alexnet_places365','alexnet_imagenet','resnet18_places365','resnet18_imagenet','resnet50_places365','resnet50_imagenet'};
conds={'Good-attended','Bad-attended','Good-distracted','Bad-distracted'}; times=-100:4:596;
if itemIndex<=6
    m=itemIndex; c=load(fullfile(root,'cache',['RSA_timecourse_data_cache_' slugs{m} '_rdm.mat']),'timecourse_RSA');
    s=load(fullfile(root,'Statistics',[slugs{m} '_canonical_inference.mat']),'result');
    map=squeeze(mean(c.timecourse_RSA,1)); clusters=s.result.cluster_results;
    base=fullfile(out,[slugs{m} '_time_resolved_RSA']); label='Spearman''s \rho'; cmap=turbo(256);
    heading=[models{m} '–' pre{m} ': canonical time-resolved RSA'];
else
    a=itemIndex-6; names={'AlexNet','ResNet18','ResNet50'}; slug=lower(names{a});
    s=load(fullfile(root,'Statistics',[slug '_delta_canonical.mat']),'D','dc');
    map=squeeze(mean(s.D,1)); clusters=s.dc; base=fullfile(out,[slug '_delta_RSA']);
    label='\Delta\rho (P365 - ImageNet)'; cmap=redblue(); heading=[names{a} ': participant-wise \DeltaRSA'];
end
L=size(map,1); lim=max(abs(map),[],'all'); f=figure('Visible','off','Color','w','Position',[40 40 1750 980]);
tl=tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
for q=1:4
    ax=nexttile(tl); imagesc(ax,times,1:L,squeeze(map(:,q,:))); set(ax,'YDir','reverse'); clim(ax,[-lim lim]); colormap(ax,cmap); hold(ax,'on');
    xline(ax,0,'--k','LineWidth',1.1); overlay(ax,clusters{q}.significant_mask,times);
    title(ax,[conds{q} ternary(itemIndex<=6,' Condition','')],'FontWeight','bold'); xlabel(ax,'Time (ms)'); ylabel(ax,'CNN Layer');
    yticks(ax,unique(round(linspace(1,L,min(L,6))))); set(ax,'FontSize',12,'LineWidth',1,'Box','on'); cb=colorbar(ax); ylabel(cb,label);
end
title(tl,heading,'FontSize',16,'FontWeight','bold'); exportgraphics(f,[base '.pdf'],'ContentType','vector'); exportgraphics(f,[base '.png'],'Resolution',300); close(f);
end
function overlay(ax,mask,times)
for l=1:size(mask,1),d=diff([false,mask(l,:),false]);a=find(d==1);b=find(d==-1)-1;for k=1:numel(a),plot(ax,times([a(k),b(k)]),[l,l],'-k','LineWidth',2.3);end,end
end
function x=ternary(test,a,b),if test,x=a;else,x=b;end,end
function c=redblue(),n=256;x=linspace(0,1,n/2)';c=[x x ones(n/2,1);ones(n/2,1) flipud(x) flipud(x)];end
