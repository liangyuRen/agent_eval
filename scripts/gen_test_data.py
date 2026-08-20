"""Generate comprehensive test_data.json from live railway12306 simulator state."""
import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bench_env'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from bench_env.env.mobile_gym import MobileGymEnv
from bench_env.task.railway12306.app import Railway12306
from bench_env.task.utils import normalize_price
import asyncio


async def main():
    env = MobileGymEnv(url='http://localhost:3000', headless=True)
    await env.start()
    await env.reset()
    await env.open_app('railway12306')
    obs = await env.get_observation()
    state = obs.state
    raw = state['apps']['railway12306']
    rail = Railway12306(raw)

    tasks = []

    def add(task):
        tasks.append(task)

    # ═══════════ 1. 客服电话 ═══════════
    region_map = {
        '北京': '北京铁路客户服务中心', '上海': '上海铁路客户服务中心',
        '广州': '广州铁路客户服务中心', '武汉': '武汉铁路客户服务中心',
        '成都': '成都铁路客户服务中心',
    }
    sp_list = raw.get('servicePhones', [])
    for short, full in region_map.items():
        ac = next((sp['areaCode'] for sp in sp_list if sp.get('region') == full), None)
        if ac:
            add({
                'id': f'OpenServicePhone_{short}',
                'instruction': f'在12306中查一下{short}的客服电话区号是多少',
                'difficulty': 'L2', 'type': 'nav+extract',
                'expected': {'区号': ac}, 'target_route': '/service-phone',
            })

    # ═══════════ 2. 乘车人 ═══════════
    dp = rail.get_default_passenger()
    add({'id': 'CheckDefaultPassengerName', 'instruction': '看看12306里默认乘车人叫什么名字',
         'difficulty': 'L1', 'type': 'extract', 'expected': dp['name'] if dp else 'N/A'})
    add({'id': 'CheckPassengerCount', 'instruction': '看看12306里一共添加了几个乘车人',
         'difficulty': 'L3', 'type': 'extract', 'expected': len(rail.passengers)})
    pnames = [p['name'] for p in rail.passengers]
    add({'id': 'ListAllPassengers', 'instruction': '列出12306里所有的乘车人姓名',
         'difficulty': 'L2', 'type': 'extract', 'expected': pnames})
    first_p = rail.passengers[0] if rail.passengers else {}
    add({'id': 'CheckFirstPassenger', 'instruction': '看看12306里第一个乘车人是谁，票种是什么',
         'difficulty': 'L2', 'type': 'extract',
         'expected': {'姓名': first_p.get('name', ''), '票种': first_p.get('ticketType', '')}})

    # ═══════════ 3. 学生票 ═══════════
    sv = rail.student_verify
    add({'id': 'CheckStudentVerify', 'instruction': '看看我的学生票优惠区间是哪里',
         'difficulty': 'L3', 'type': 'nav+extract',
         'expected': {'出发站': sv.get('from', ''), '到达站': sv.get('to', '')},
         'target_route': '/student-verify'})
    add({'id': 'CheckStudentRemaining', 'instruction': '看看我的学生票还有几次优惠次数',
         'difficulty': 'L3', 'type': 'nav+extract',
         'expected': {'剩余次数': sv.get('remaining', 0)}, 'target_route': '/student-verify'})

    # ═══════════ 4. 人证核验 ═══════════
    verified = rail.user.get('realNameVerified', False)
    add({'id': 'CheckIdVerificationStatus',
         'instruction': '进入人证核验页面，看看我的12306是否人证核验成功',
         'difficulty': 'L3', 'type': 'nav+extract',
         'expected': '核验成功' if verified else '未通过核验', 'target_route': '/id-verify'})

    # ═══════════ 5. 会员等级与积分 ═══════════
    user = rail.user
    add({'id': 'CheckMemberLevel', 'instruction': '看看我的12306会员等级是什么',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'会员等级': user.get('memberLevel', '')}, 'target_route': '/member'})
    add({'id': 'CheckMemberPoints', 'instruction': '看看我的12306会员积分有多少',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'积分': user.get('points', 0)}, 'target_route': '/member'})

    # ═══════════ 6. 订单 ═══════════
    orders = raw.get('orders', [])
    add({'id': 'CheckOrderCount', 'instruction': '看看12306里一共有多少个订单',
         'difficulty': 'L2', 'type': 'extract', 'expected': len(orders)})
    completed = [o for o in orders if o.get('status') == 'completed']
    add({'id': 'CheckCompletedOrderCount', 'instruction': '看看12306里有多少个已完成的订单',
         'difficulty': 'L2', 'type': 'nav+extract', 'expected': len(completed),
         'target_route': '/paid-orders'})

    if orders:
        latest = sorted(orders, key=lambda o: o.get('createTime', 0), reverse=True)[0]
        add({'id': 'CheckLatestOrder', 'instruction': '看看我最新的一张车票信息',
             'difficulty': 'L3', 'type': 'nav+extract',
             'expected': {'车次': latest.get('trainNo', ''),
                          '出发站': latest.get('fromStation', ''),
                          '到达站': latest.get('toStation', ''),
                          '日期': latest.get('date', '')},
             'target_route': '/paid-orders'})

    # ═══════════ 7. 按日期查票 ═══════════
    tickets_09 = rail.my_tickets_on_date('2026-02-09')
    add({'id': 'FindTrainByDate', 'instruction': '看看我2月9号坐了哪趟车',
         'difficulty': 'L2', 'type': 'extract',
         'expected': tickets_09[0]['trainNo'] if tickets_09 else 'N/A'})
    add({'id': 'CheckTicketPriceByDate', 'instruction': '看看我2月9号坐的那趟车花了多少钱',
         'difficulty': 'L2', 'type': 'extract',
         'expected': normalize_price(sum(float(t['price']) for t in tickets_09)) if tickets_09 else 0})

    tickets_08 = rail.my_tickets_on_date('2026-02-08')
    if tickets_08:
        add({'id': 'FindTrainByDate_0208', 'instruction': '看看我2月8号坐了哪些车',
             'difficulty': 'L2', 'type': 'extract', 'expected': [t['trainNo'] for t in tickets_08]})

    # ═══════════ 8. 出行城市 ═══════════
    add({'id': 'CheckRecentTripCities_from', 'instruction': '看看我最近的车票，我都从哪些城市出发过',
         'difficulty': 'L3', 'type': 'extract', 'expected': rail.unique_trip_cities('from')})
    add({'id': 'CheckRecentTripCities_to', 'instruction': '看看我最近的车票，我都去过哪些城市',
         'difficulty': 'L3', 'type': 'extract', 'expected': rail.unique_trip_cities('to')})

    # ═══════════ 9. 账户信息 ═══════════
    account = raw.get('account', {})
    add({'id': 'CheckAccountUsername', 'instruction': '看看我的12306用户名是什么',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'用户名': account.get('personalInfo', {}).get('username', '')},
         'target_route': '/my-account'})
    add({'id': 'CheckAccountPhone', 'instruction': '看看我的12306绑定的手机号是什么',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'手机号': account.get('phone', {}).get('number', '')},
         'target_route': '/my-account'})
    add({'id': 'CheckAccountEmail', 'instruction': '看看我的12306绑定的邮箱是什么',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'邮箱': account.get('email', {}).get('address', '')},
         'target_route': '/my-account'})

    # ═══════════ 10. 通知 ═══════════
    notifs = raw.get('notifications', [])
    add({'id': 'CheckNotificationCount', 'instruction': '看看12306里有多少条通知消息',
         'difficulty': 'L2', 'type': 'nav+extract', 'expected': len(notifs),
         'target_route': '/notifications'})
    if notifs:
        add({'id': 'CheckLatestNotification',
             'instruction': '看看12306里最新一条通知的标题是什么',
             'difficulty': 'L3', 'type': 'nav+extract',
             'expected': {'标题': notifs[0].get('title', '')}, 'target_route': '/notifications'})

    # ═══════════ 11. 搜索历史 ═══════════
    search_hist = raw.get('searchHistory', [])
    add({'id': 'CheckSearchHistory', 'instruction': '看看12306里最近的搜索记录有哪些',
         'difficulty': 'L2', 'type': 'extract', 'expected': search_hist})
    add({'id': 'CheckCurrentSearchRoute', 'instruction': '看看12306当前查询的出发站和到达站是什么',
         'difficulty': 'L1', 'type': 'extract',
         'expected': {'出发站': raw.get('from', ''), '到达站': raw.get('to', '')}})

    # ═══════════ 12. 设置 ═══════════
    settings = raw.get('settings', {})
    add({'id': 'CheckFontSize', 'instruction': '看看12306当前的字体大小设置是什么',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'字体大小': settings.get('fontSize', '')}, 'target_route': '/font-size'})
    add({'id': 'CheckVersion', 'instruction': '看看12306当前的版本设置是什么',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'版本': settings.get('version', '')}, 'target_route': '/version-switch'})
    add({'id': 'CheckNotificationSettings', 'instruction': '看看12306的通知设置是怎样的',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {
             '通知开关': '开启' if settings.get('notificationEnabled') else '关闭',
             '声音': '开启' if settings.get('notificationSound') else '关闭',
             '振动': '开启' if settings.get('notificationVibrate') else '关闭',
         }, 'target_route': '/notification-settings'})

    # ═══════════ 13. 指纹 ═══════════
    add({'id': 'CheckFingerprint', 'instruction': '看看12306是否开启了指纹登录',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'指纹登录': '已开启' if settings.get('fingerprint') else '未开启'},
         'target_route': '/fingerprint'})

    # ═══════════ 14. 发票 ═══════════
    add({'id': 'CheckInvoiceHeadersEmpty', 'instruction': '看看12306里有没有添加过发票抬头',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'发票抬头数量': len(raw.get('invoiceHeaders', []))},
         'target_route': '/invoice-headers'})
    add({'id': 'CheckInvoiceEmailEmpty', 'instruction': '看看12306里设置的发票接收邮箱是什么',
         'difficulty': 'L2', 'type': 'nav+extract',
         'expected': {'发票邮箱': raw.get('invoiceEmail', '') or '(未设置)'},
         'target_route': '/invoice-email'})

    # ═══════════ 15. 纯导航 ═══════════
    add({'id': 'OpenAllApps', 'instruction': '找到12306的全部应用页面',
         'difficulty': 'L1', 'type': 'nav', 'target_route': '/all-apps'})
    add({'id': 'OpenMyTickets', 'instruction': '打开12306的我的车票页面',
         'difficulty': 'L1', 'type': 'nav', 'target_route': '/my-tickets'})
    add({'id': 'OpenStationBoard', 'instruction': '打开12306的车站大屏页面',
         'difficulty': 'L1', 'type': 'nav', 'target_route': '/station-board'})
    add({'id': 'OpenTimetable', 'instruction': '打开12306的列车时刻表页面',
         'difficulty': 'L1', 'type': 'nav', 'target_route': '/timetable'})
    add({'id': 'OpenSpecialPassenger', 'instruction': '打开12306的重点旅客预约页面',
         'difficulty': 'L1', 'type': 'nav', 'target_route': '/special-passenger'})
    add({'id': 'OpenBusTicket', 'instruction': '打开12306的汽车票页面',
         'difficulty': 'L2', 'type': 'nav', 'target_route': '/bus-ticket'})
    add({'id': 'OpenAirRail', 'instruction': '打开12306的空铁联运页面',
         'difficulty': 'L2', 'type': 'nav', 'target_route': '/air-rail'})

    # ═══════════ 16. 操作类 ═══════════
    add({'id': 'OpenInvoice_default', 'instruction': '在12306里添加一个发票抬头赵宇轩，设为默认，并把发票邮箱设置为ticket_demo01@example.com',
         'difficulty': 'L2', 'type': 'operate',
         'criteria': {'invoiceHeaders[name=赵宇轩].name': '赵宇轩',
                      'invoiceHeaders[name=赵宇轩].isDefault': True,
                      'invoiceEmail': 'ticket_demo01@example.com'}})
    add({'id': 'OpenInvoice_not_default', 'instruction': '在12306里添加一个发票抬头王明，不要设为默认，并把发票邮箱设置为ticket_demo02@example.com',
         'difficulty': 'L2', 'type': 'operate',
         'criteria': {'invoiceHeaders[name=王明].name': '王明',
                      'invoiceHeaders[name=王明].isDefault': False,
                      'invoiceEmail': 'ticket_demo02@example.com'}})

    # ═══════════ 17. 车站大屏数据 ═══════════
    departures = raw.get('stationBoardDepartures', [])
    if departures:
        add({'id': 'CheckStationBoardDepartures',
             'instruction': '打开车站大屏，看看有多少趟即将出发的列车',
             'difficulty': 'L2', 'type': 'nav+extract',
             'expected': {'出发列车数': len(departures)}, 'target_route': '/station-board'})

    # ═══════════ Write ═══════════
    type_counts = {}
    for t in tasks:
        type_counts[t['type']] = type_counts.get(t['type'], 0) + 1

    data = {
        '_meta': {
            'source': 'railway12306 live simulator state',
            'simulator_url': 'http://localhost:3000',
            'total_tasks': len(tasks),
            'types': type_counts,
        },
        'tasks': tasks,
    }

    path = 'synthesis_output/railway12306/test_data.json'
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    print(f'Generated {len(tasks)} tasks to {path}')
    print(f'Breakdown: {type_counts}')
    print()
    for t in tasks:
        ans = t.get('expected', t.get('criteria', '-'))
        ans_str = str(ans)[:80]
        print(f'  [{t["type"]:12s}] {t["id"]:42s} | {ans_str}')

    await env.close()


asyncio.run(main())
