function generate_quadriga(out_root, samples_per_config, shard_size, seed, export_all_views)
% Static independent drops, QuaDRiGa 2.8.x. Run after adding quadriga_src.
% Compact default: generate_quadriga('D:/FM_quadriga',128,64,42)
% Export all six N/K files: generate_quadriga('D:/FM_quadriga',128,64,42,true)
% Both modes simulate each physical drop ONCE; subarrays/bands are exact views.
% UMi/UMa each folder contains both LoS and NLoS; import a whole folder.
% Sources: github.com/fraunhoferhhi/QuaDRiGa (qd_layout, qd_arrayant).
if nargin<1, out_root='quadriga_static'; end
if nargin<2, samples_per_config=5000; end
if nargin<3, shard_size=128; end
if nargin<4, seed=42; end
if nargin<5, export_all_views=false; end
N_grid=[32,64]; K_grid=[32,64,128];
assert(exist('qd_layout','class')==8, 'Add QuaDRiGa quadriga_src to MATLAB path first');
fc=3.5e9; scs=30e3; N=64; K=128; lambda=299792458/fc;
freq=(-K/2:K/2-1)*scs;
for env=1:2
    names={'UMi','UMa'}; folder=fullfile(out_root,names{env}); if ~exist(folder,'dir'), mkdir(folder); end
    for los_flag=0:1
        scenario=sprintf('3GPP_38.901_%s_%s',names{env},ternary(los_flag,'LOS','NLOS'));
        for first=1:shard_size:samples_per_config
            last=min(first+shard_size-1,samples_per_config); B=last-first+1;
            file=fullfile(folder,sprintf('%s_%06d.h5',scenario,first));
            if exist(file,'file'), error('Refusing to overwrite %s',file); end
            H=complex(zeros(K,N,B,'single')); pos=zeros(3,B,'single'); ds=zeros(1,B); ids=zeros(1,B,'int64');
            for j=1:B
                drop=first+j-1; id=(env-1)*2*samples_per_config+los_flag*samples_per_config+drop-1;
                rng(seed+id,'twister');
                sp=qd_simulation_parameters; sp.center_frequency=fc; sp.use_3GPP_baseline=true;
                sp.show_progress_bars=false; sp.use_absolute_delays=true;
                l=qd_layout(sp); l.no_tx=1; l.no_rx=1;
                height=10; radius_max=200; if env==2, height=25; radius_max=500; end
                radius=sqrt(10^2+rand*(radius_max^2-10^2)); az=2*pi*rand;
                l.tx_position=[0;0;height]; l.rx_position=[radius*cos(az);radius*sin(az);1.5];
                tx=qd_arrayant('omni'); tx.copy_element(1,2:N);
                tx.element_position=[zeros(1,N); ((0:N-1)-(N-1)/2)*lambda/2; zeros(1,N)];
                tx.center_frequency=fc; l.tx_array=tx; l.rx_array=qd_arrayant('omni');
                l.set_scenario(scenario);
                c=l.get_channels; c=c(1);
                coeff=reshape(c.coeff(1,:,:,1),N,[]);
                delays=c.delay;
                if ~c.individual_delays
                    tau=repmat(reshape(delays(:,1),1,[]),N,1);
                else
                    tau=reshape(delays(1,:,:,1),N,[]);
                end
                assert(isequal(size(tau),size(coeff)),'Unexpected channel delay shape');
                for ant=1:N
                    H(:,ant,j)=single(exp(-2i*pi*freq(:)*tau(ant,:))*coeff(ant,:).');
                end
                % Physical label from all retained paths at one central element,
                % before CFR band limitation; no FFT delay estimation.
                power=abs(coeff(N/2,:)).^2; t=tau(N/2,:); mean_t=sum(power.*t)/sum(power);
                ds(j)=sqrt(sum(power.*(t-mean_t).^2)/sum(power));
                pos(:,j)=single(l.rx_position); ids(j)=int64(id);
            end
            mother_power=reshape(mean(mean(abs(H).^2,1),2),1,B);
            if export_all_views, ns=N_grid; ks=K_grid; else, ns=N; ks=K; end
            for nv=ns
                for kv=ks
                    if export_all_views
                        view_folder=fullfile(folder,sprintf('N%d_K%d',nv,kv));
                        if ~exist(view_folder,'dir'), mkdir(view_folder); end
                    else
                        view_folder=folder;
                    end
                    target=fullfile(view_folder,sprintf('%s_%06d.h5',scenario,first));
                    if exist(target,'file'), error('Refusing to overwrite %s',target); end
                    ai=(N-nv)/2+(1:nv); ki=(K-kv)/2+(1:kv);
                    view=H(ki,ai,:);  % same phase centre / frequency bins, no re-generation
                    % MATLAB HDF5 dimension reversal -> Python [B,N,K].
                    put(target,'h_real',real(view),[kv,nv,B]); put(target,'h_imag',imag(view),[kv,nv,B]);
                    put(target,'position',pos); put(target,'sample_id',ids); put(target,'group_id',ids);
                    put(target,'los',int64(ones(1,B)*los_flag)); put(target,'delay_spread_s',ds);
                    put(target,'mother_power',mother_power);
                    h5writeatt(target,'/','fc_hz',fc); h5writeatt(target,'/','scs_hz',scs);
                    h5writeatt(target,'/','n_ant',nv); h5writeatt(target,'/','n_sc',kv);
                    h5writeatt(target,'/','scenario',scenario); h5writeatt(target,'/','seed',seed);
                    h5writeatt(target,'/','static',int32(1));
                    fprintf('%s: %d drops\n',target,B);
                end
            end
        end
    end
end
config=struct('fc_hz',fc,'scs_hz',scs,'n_ant',N,'n_sc',K,'samples_per_config',samples_per_config,'seed',seed,'array','centered world-y half-wavelength ULA','static',true,'ds_label','central element full-path weighted RMS delay','n_ant_grid',N_grid,'n_sc_grid',K_grid,'export_all_views',export_all_views);
fid=fopen(fullfile(out_root,'generation_config.json'),'w'); fprintf(fid,'%s',jsonencode(config)); fclose(fid);
end
function put(file,name,value,sz)
if nargin<4, sz=size(value); end
h5create(file,['/' name],sz,'Datatype',class(value)); h5write(file,['/' name],value);
end
function s=ternary(condition,a,b)
if condition, s=a; else, s=b; end
end
