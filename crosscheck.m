function crosscheck(filename)
% 对两种底盘分别累计积分。差速底盘从左右轮边缘速度还原运动。
data = readmatrix(filename);
assert(isequal(size(data), [480, 10]) && all(isfinite(data),"all"));
opts = odeset("RelTol",1e-11,"AbsTol",1e-13);
for kind = 0:1
    rows = data(data(:,1)==kind,:);
    assert(size(rows,1)==240);
    q = [1;-2;3.1];
    peak = zeros(3,1);
    for i = 1:size(rows,1)
        a = rows(i,:);
        if kind == 1
            v = (a(6)+a(7))/2;
            w = (a(7)-a(6))/a(2);
            assert(max(abs([v,w]-a(4:5))) < 1e-12);
        else
            v = a(4);
            w = v*tan(a(5))/a(2);
        end
        [~,states] = ode45(@(~,z) [v*cos(z(3));v*sin(z(3));w], [0,a(3)], q, opts);
        q = states(end,:)';
        d = q - a(8:10)';
        d(3) = atan2(sin(d(3)),cos(d(3)));
        peak = max(peak,abs(d));
    end
    fprintf('kind=%d N=%d dx=%.4g dy=%.4g yaw=%.4g\n',kind,size(rows,1),peak);
    assert(max(peak)<1e-8);
end
end
