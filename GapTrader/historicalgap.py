import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Try to import candlestick module
try:
    from mplfinance.original_flavor import candlestick_ohlc
    import matplotlib.dates as mdates
    mplfinance_available = True
except ImportError:
    mplfinance_available = False
    print("Note: For candlestick charts, install: pip install mplfinance")

plt.style.use('dark_background')
plt.rcParams['figure.figsize'] = [20, 12]
plt.rcParams['font.size'] = 12

# =================== CONFIGURATION ===================
TICKER = "^NSEI"  # NIFTY 50
LOOKBACK_YEARS = 2
MIN_GAP_PERCENT = 0.2
MAX_GAPS_TO_SHOW = 15  # Limit number of gaps shown to reduce clutter

# =================== DATA FETCHING ===================
def fetch_data():
    """Fetch data and handle MultiIndex columns properly"""
    print(f"Fetching {TICKER} data...")
    end_date = datetime.now()
    start_date = end_date - timedelta(days=LOOKBACK_YEARS * 365)
    
    data = yf.download(TICKER, start=start_date, end=end_date, progress=False)
    
    if data.empty:
        print("❌ No data received")
        return None
    
    # Handle MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col 
                       for col in data.columns]
    
    data = data.reset_index()
    
    # Standardize column names
    column_map = {}
    for col in data.columns:
        if 'Date' in str(col):
            column_map[col] = 'Date'
        elif 'Open' in str(col):
            column_map[col] = 'Open'
        elif 'High' in str(col):
            column_map[col] = 'High'
        elif 'Low' in str(col):
            column_map[col] = 'Low'
        elif 'Close' in str(col):
            column_map[col] = 'Close'
        elif 'Volume' in str(col):
            column_map[col] = 'Volume'
    
    data = data.rename(columns=column_map)
    
    required_cols = ['Date', 'Open', 'High', 'Low', 'Close']
    missing_cols = [col for col in required_cols if col not in data.columns]
    if missing_cols:
        print(f"❌ Missing columns: {missing_cols}")
        return None
    
    data['Date'] = pd.to_datetime(data['Date'])
    
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors='coerce')
    
    print(f"✓ Data fetched: {len(data)} trading days")
    print(f"✓ Period: {data['Date'].min().date()} to {data['Date'].max().date()}")
    
    return data

# =================== GAP DETECTION WITH FILL TRACKING ===================
def find_gaps(data):
    """Find all gaps and track when they're filled"""
    gaps = []
    active_gaps = []
    
    for i in range(1, len(data)):
        prev_row = data.iloc[i-1]
        curr_row = data.iloc[i]
        
        prev_high = float(prev_row['High'])
        prev_low = float(prev_row['Low'])
        curr_low = float(curr_row['Low'])
        curr_high = float(curr_row['High'])
        curr_close = float(curr_row['Close'])
        curr_date = curr_row['Date']
        
        # Check for new gap UP
        if curr_low > prev_high:
            gap_size = ((curr_low - prev_high) / prev_high) * 100
            if gap_size >= MIN_GAP_PERCENT:
                new_gap = {
                    'gap_date': curr_date,
                    'type': 'UP',
                    'top': curr_low,
                    'bottom': prev_high,
                    'size': gap_size,
                    'prev_close': float(prev_row['Close']),
                    'gap_open': float(curr_row['Open']),
                    'gap_close': curr_close,
                    'filled': False,
                    'fill_date': None,
                    'days_to_fill': None,
                    'fill_price': None,
                    'max_fill_pct': 0
                }
                gaps.append(new_gap)
                active_gaps.append(new_gap.copy())
        
        # Check for new gap DOWN
        elif curr_high < prev_low:
            gap_size = ((prev_low - curr_high) / prev_low) * 100
            if gap_size >= MIN_GAP_PERCENT:
                new_gap = {
                    'gap_date': curr_date,
                    'type': 'DOWN',
                    'top': prev_low,
                    'bottom': curr_high,
                    'size': gap_size,
                    'prev_close': float(prev_row['Close']),
                    'gap_open': float(curr_row['Open']),
                    'gap_close': curr_close,
                    'filled': False,
                    'fill_date': None,
                    'days_to_fill': None,
                    'fill_price': None,
                    'max_fill_pct': 0
                }
                gaps.append(new_gap)
                active_gaps.append(new_gap.copy())
        
        # Check if any active gaps are filled
        for gap in active_gaps[:]:
            if gap['filled']:
                continue
                
            days_since_gap = (curr_date - gap['gap_date']).days
            
            if gap['type'] == 'UP':
                if curr_low <= gap['bottom']:
                    gap['filled'] = True
                    gap['fill_date'] = curr_date
                    gap['days_to_fill'] = days_since_gap
                    gap['fill_price'] = curr_close
                    active_gaps.remove(gap)
                else:
                    if curr_low < gap['top']:
                        fill_pct = ((gap['top'] - curr_low) / (gap['top'] - gap['bottom'])) * 100
                        gap['max_fill_pct'] = max(gap['max_fill_pct'], fill_pct)
            else:
                if curr_high >= gap['top']:
                    gap['filled'] = True
                    gap['fill_date'] = curr_date
                    gap['days_to_fill'] = days_since_gap
                    gap['fill_price'] = curr_close
                    active_gaps.remove(gap)
                else:
                    if curr_high > gap['bottom']:
                        fill_pct = ((curr_high - gap['bottom']) / (gap['top'] - gap['bottom'])) * 100
                        gap['max_fill_pct'] = max(gap['max_fill_pct'], fill_pct)
    
    if gaps:
        gaps_df = pd.DataFrame(gaps)
        print(f"\n✓ Found {len(gaps_df)} gaps ≥{MIN_GAP_PERCENT}%")
        return gaps_df
    else:
        print(f"\n✗ No gaps ≥{MIN_GAP_PERCENT}% found")
        return pd.DataFrame()

# =================== ANALYZE GAPS ===================
def analyze_gaps(gaps_df):
    """Analyze gaps with status determination"""
    if gaps_df.empty:
        return pd.DataFrame()
    
    results = []
    
    for _, gap in gaps_df.iterrows():
        # Determine status
        if gap['filled']:
            status = 'FILLED'
            status_desc = f"Filled on {gap['fill_date'].strftime('%Y-%m-%d')}"
        else:
            status = 'ACTIVE'
            status_desc = f"Active for {(datetime.now().date() - gap['gap_date'].date()).days} days"
        
        results.append({
            'gap_date': gap['gap_date'],
            'gap_type': gap['type'],
            'gap_size': gap['size'],
            'gap_top': gap['top'],
            'gap_bottom': gap['bottom'],
            'zone': f"{int(gap['bottom']):,} - {int(gap['top']):,}",
            'status': status,
            'fill_date': gap['fill_date'],
            'days_to_fill': gap['days_to_fill'],
            'fill_price': gap['fill_price'],
            'prev_close': gap['prev_close'],
            'gap_open': gap['gap_open'],
            'gap_close': gap['gap_close'],
            'max_fill_pct': gap['max_fill_pct'],
            'status_desc': status_desc
        })
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('gap_date', ascending=False).reset_index(drop=True)
    return results_df

# =================== CLEAN VISUALIZATION CHART ===================
def create_clean_gap_chart(data, analysis_df):
    """Create clean chart with horizontal lines only until gap fill"""
    # Filter to show only recent gaps to reduce clutter
    if len(analysis_df) > MAX_GAPS_TO_SHOW:
        print(f"Showing only {MAX_GAPS_TO_SHOW} most recent gaps to avoid clutter")
        display_df = analysis_df.head(MAX_GAPS_TO_SHOW)
    else:
        display_df = analysis_df
    
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(20, 14), 
                           gridspec_kw={'height_ratios': [3, 1]})
    ax1, ax2 = axes
    
    # Prepare data for plotting
    plot_data = data.copy()
    plot_data['Date_num'] = mdates.date2num(plot_data['Date'])
    
    # Create OHLC data
    ohlc_data = []
    for i in range(len(plot_data)):
        row = plot_data.iloc[i]
        ohlc_data.append([
            float(row['Date_num']),
            float(row['Open']),
            float(row['High']),
            float(row['Low']),
            float(row['Close'])
        ])
    
    # Plot candlestick or line chart
    if mplfinance_available:
        try:
            candlestick_ohlc(ax1, ohlc_data, width=0.6, 
                           colorup='#26a69a', colordown='#ef5350', alpha=0.8)
        except:
            ax1.plot(plot_data['Date'], plot_data['Close'], 'w-', linewidth=2, alpha=0.8)
    else:
        ax1.plot(plot_data['Date'], plot_data['Close'], 'w-', linewidth=2, alpha=0.8)
    
    # Plot gaps with horizontal lines that stop at fill points
    if not display_df.empty:
        for idx, gap in display_df.iterrows():
            gap_date = gap['gap_date']
            gap_type = gap['gap_type']
            top = gap['gap_top']
            bottom = gap['gap_bottom']
            
            # Convert dates to numbers
            gap_date_num = mdates.date2num(gap_date)
            
            # Determine end date for horizontal lines
            if gap['status'] == 'FILLED' and gap['fill_date'] is not None:
                end_date_num = mdates.date2num(gap['fill_date'])
            else:
                end_date_num = plot_data['Date_num'].iloc[-1]
            
            # Set colors and styles based on gap status
            if gap['status'] == 'FILLED':
                if gap_type == 'UP':
                    line_color = '#4CAF50'  # Green
                    line_style = '--'
                    line_alpha = 0.4
                    fill_alpha = 0.1
                else:
                    line_color = '#F44336'  # Red
                    line_style = '--'
                    line_alpha = 0.4
                    fill_alpha = 0.1
            else:
                if gap_type == 'UP':
                    line_color = '#00E676'  # Bright green
                    line_style = '-'
                    line_alpha = 0.7
                    fill_alpha = 0.15
                else:
                    line_color = '#FF5252'  # Bright red
                    line_style = '-'
                    line_alpha = 0.7
                    fill_alpha = 0.15
            
            # Draw horizontal lines for top and bottom of gap
            ax1.hlines(y=top, xmin=gap_date_num, xmax=end_date_num, 
                      colors=line_color, linestyles=line_style, 
                      linewidth=1.5, alpha=line_alpha, label=f"Gap {gap_type}")
            
            ax1.hlines(y=bottom, xmin=gap_date_num, xmax=end_date_num, 
                      colors=line_color, linestyles=line_style, 
                      linewidth=1.5, alpha=line_alpha)
            
            # Fill between the lines (gap zone)
            x_fill = [gap_date_num, end_date_num, end_date_num, gap_date_num]
            y_fill = [bottom, bottom, top, top]
            ax1.fill(x_fill, y_fill, color=line_color, alpha=fill_alpha)
            
            # Add marker at gap generation point
            ax1.plot(gap_date_num, (top + bottom) / 2, 'o', markersize=8,
                    color=line_color, markeredgecolor='white', markeredgewidth=1.5,
                    zorder=5)
            
            # Add marker at fill point if filled
            if gap['status'] == 'FILLED' and gap['fill_date'] is not None:
                fill_date_num = mdates.date2num(gap['fill_date'])
                fill_y = gap['fill_price']
                ax1.plot(fill_date_num, fill_y, 's', markersize=9,
                        color='yellow', markeredgecolor='black', markeredgewidth=1.5,
                        zorder=6)
                
                # Add thin connecting line
                ax1.plot([gap_date_num, fill_date_num], [(top + bottom) / 2, fill_y],
                        'w-', linewidth=1, alpha=0.3, zorder=4)
            
            # Add annotation
            mid_price = (top + bottom) / 2
            gap_info = f"{gap_type} {gap['gap_size']:.1f}%\n{int(bottom):,}"
            
            # Position annotation to avoid overlap
            annotation_y = mid_price
            if idx % 2 == 0:
                annotation_offset = (top - bottom) * 0.3
            else:
                annotation_offset = -(top - bottom) * 0.3
            
            ax1.annotate(gap_info,
                        xy=(gap_date_num, mid_price),
                        xytext=(-50, annotation_offset),
                        textcoords='offset points',
                        color='white',
                        fontsize=9,
                        bbox=dict(boxstyle='round', facecolor=line_color, alpha=0.7),
                        ha='right',
                        va='center')
    
    # Format chart
    ax1.set_title(f'{TICKER} Gap Analysis - Clean View (Lines Stop at Fill Points)', 
                 fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('Price', fontsize=12)
    ax1.grid(True, alpha=0.2, linestyle='--')
    
    # Format x-axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %d, %Y'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # Create custom legend
    legend_elements = [
        plt.Line2D([0], [0], color='#00E676', lw=2, linestyle='-', label='Active UP Gap'),
        plt.Line2D([0], [0], color='#FF5252', lw=2, linestyle='-', label='Active DOWN Gap'),
        plt.Line2D([0], [0], color='#4CAF50', lw=2, linestyle='--', label='Filled UP Gap'),
        plt.Line2D([0], [0], color='#F44336', lw=2, linestyle='--', label='Filled DOWN Gap'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#00E676', 
                  markersize=10, label='Gap Generated'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='yellow', 
                  markersize=10, label='Gap Filled')
    ]
    ax1.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    # Volume subplot
    ax2.bar(plot_data['Date'], plot_data['Volume'], color='gray', alpha=0.7, width=0.8)
    ax2.set_ylabel('Volume', fontsize=12)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d, %Y'))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    ax2.grid(True, alpha=0.2, linestyle='--')
    
    plt.tight_layout()
    return fig

# =================== PRINT GAP SUMMARY ===================
def print_gap_summary(analysis_df):
    """Print concise gap summary"""
    if analysis_df.empty:
        return
    
    print("\n" + "="*110)
    print("GAP SUMMARY")
    print("="*110)
    print(f"{'No.':>3} {'Gap Date':<12} {'Type':<6} {'Size':<6} {'Zone':<25} {'Status':<15} {'Fill Date':<12} {'Days':<6}")
    print("-"*110)
    
    # Show limited number of gaps
    display_df = analysis_df.head(MAX_GAPS_TO_SHOW)
    
    for idx, row in display_df.iterrows():
        gap_date_str = row['gap_date'].strftime('%Y-%m-%d')
        
        if row['fill_date']:
            fill_date_str = row['fill_date'].strftime('%Y-%m-%d')
            days_str = f"{row['days_to_fill']}"
        else:
            fill_date_str = "---"
            days_str = "---"
        
        # Color coding
        if row['gap_type'] == 'UP':
            type_str = "↑ UP"
            type_color = "\033[92m"
        else:
            type_str = "↓ DOWN"
            type_color = "\033[91m"
        
        if row['status'] == 'FILLED':
            status_str = "✓ FILLED"
            status_color = "\033[92m"
        else:
            status_str = "● ACTIVE"
            status_color = "\033[94m"
        
        print(f"{idx+1:>3}. {gap_date_str:<12} "
              f"{type_color}{type_str:<6}\033[0m "
              f"{row['gap_size']:>5.1f}% "
              f"{row['zone']:<25} "
              f"{status_color}{status_str:<15}\033[0m "
              f"{fill_date_str:<12} "
              f"{days_str:<6}")
    
    if len(analysis_df) > MAX_GAPS_TO_SHOW:
        print(f"\n... and {len(analysis_df) - MAX_GAPS_TO_SHOW} more gaps (total: {len(analysis_df)})")

# =================== PRINT STATISTICS ===================
def print_statistics(analysis_df):
    """Print gap statistics"""
    if analysis_df.empty:
        return
    
    print("\n" + "="*110)
    print("GAP STATISTICS")
    print("="*110)
    
    total = len(analysis_df)
    up = len(analysis_df[analysis_df['gap_type'] == 'UP'])
    down = len(analysis_df[analysis_df['gap_type'] == 'DOWN'])
    filled = len(analysis_df[analysis_df['status'] == 'FILLED'])
    active = total - filled
    
    print(f"\n📊 Counts:")
    print(f"   Total: {total}")
    print(f"   • UP: {up} ({up/total*100:.1f}%)")
    print(f"   • DOWN: {down} ({down/total*100:.1f}%)")
    print(f"   • Filled: {filled} ({filled/total*100:.1f}%)")
    print(f"   • Active: {active} ({active/total*100:.1f}%)")
    
    print(f"\n📈 Size Analysis:")
    print(f"   Average: {analysis_df['gap_size'].mean():.2f}%")
    print(f"   Max: {analysis_df['gap_size'].max():.2f}%")
    print(f"   Min: {analysis_df['gap_size'].min():.2f}%")
    
    if filled > 0:
        filled_df = analysis_df[analysis_df['status'] == 'FILLED']
        print(f"\n⏱️ Fill Time:")
        print(f"   Average: {filled_df['days_to_fill'].mean():.1f} days")
        print(f"   Fastest: {filled_df['days_to_fill'].min():.0f} days")
        print(f"   Slowest: {filled_df['days_to_fill'].max():.0f} days")
    
    # Recent activity
    recent = analysis_df.head(3)
    print(f"\n🎯 Recent Activity:")
    for _, gap in recent.iterrows():
        date_str = gap['gap_date'].strftime('%b %d')
        arrow = "↑" if gap['gap_type'] == 'UP' else "↓"
        
        if gap['status'] == 'FILLED':
            fill_date_str = gap['fill_date'].strftime('%b %d')
            print(f"   {date_str}: {arrow} {gap['gap_size']:.1f}% → Filled {fill_date_str} ({gap['days_to_fill']} days)")
        else:
            print(f"   {date_str}: {arrow} {gap['gap_size']:.1f}% → Still active ({gap['max_fill_pct']:.0f}% filled)")

# =================== SAVE RESULTS ===================
def save_results(data, analysis_df):
    """Save analysis results"""
    if analysis_df.empty:
        return
    
    # Save price data
    data.to_csv('nifty_price_data.csv', index=False)
    
    # Save gap analysis
    save_df = analysis_df.copy()
    save_df['gap_date'] = save_df['gap_date'].dt.strftime('%Y-%m-%d')
    save_df['fill_date'] = save_df['fill_date'].apply(
        lambda x: x.strftime('%Y-%m-%d') if pd.notnull(x) else ''
    )
    
    save_df.to_csv('nifty_gap_analysis.csv', index=False)
    
    print("\n💾 Saved Files:")
    print("   • nifty_price_data.csv")
    print("   • nifty_gap_analysis.csv")

# =================== MAIN FUNCTION ===================
def main():
    print("="*80)
    print("NIFTY GAP ANALYSIS - CLEAN VISUALIZATION")
    print("="*80)
    print(f"Ticker: {TICKER}")
    print(f"Lookback: {LOOKBACK_YEARS} year(s)")
    print(f"Min gap: {MIN_GAP_PERCENT}%")
    print(f"Max gaps shown: {MAX_GAPS_TO_SHOW}")
    print("="*80)
    
    try:
        # Fetch data
        print("\n1️⃣ Fetching data...")
        data = fetch_data()
        if data is None:
            return
        
        # Find gaps
        print("\n2️⃣ Detecting gaps...")
        gaps_df = find_gaps(data)
        if gaps_df.empty:
            return
        
        # Analyze gaps
        print("\n3️⃣ Analyzing gaps...")
        analysis_df = analyze_gaps(gaps_df)
        print(f"✓ Analyzed {len(analysis_df)} gaps")
        
        # Print summary
        print_gap_summary(analysis_df)
        print_statistics(analysis_df)
        
        # Create clean chart
        print("\n4️⃣ Creating clean chart (lines stop at fill points)...")
        fig = create_clean_gap_chart(data, analysis_df)
        
        # Save results
        print("\n5️⃣ Saving results...")
        save_results(data, analysis_df)
        
        # Save and show chart
        plt.savefig('nifty_gap_analysis_clean.png', dpi=150, 
                   bbox_inches='tight', facecolor='black', edgecolor='black')
        print("   • nifty_gap_analysis_clean.png")
        
        plt.show()
        
        print("\n" + "="*80)
        print("✅ ANALYSIS COMPLETE!")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

# =================== RUN SCRIPT ===================
if __name__ == "__main__":
    main()